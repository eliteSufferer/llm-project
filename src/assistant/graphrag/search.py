"""Два режима поиска по графу. Требования FR-4, FR-5 и FR-10."""

import re
from collections import Counter
from itertools import combinations

import networkx as nx
from pydantic import BaseModel, ValidationError

from assistant.graphrag.communities import replacement_chain
from assistant.graphrag.naming import exact_names
from assistant.infra.grounding import code_type, find_codes
from assistant.infra.llm import LLMClient
from assistant.infra.schemas import MAP_SCHEMA, Answer, Community, KnowledgeBase

REFUSAL = "В базе знаний не найдено."
MAX_FACT_CHARS = 3000
MAX_PATH_EDGES = 3
MAX_NEIGHBOURHOOD_FACTS = 40
MAX_GLOBAL_SOURCES = 10
TYPE_ORDER = ("INDICATES", "FIXED_BY", "BELONGS_TO", "HAS_PART", "IS_A", "REPLACED_BY", "SUPPLIED_BY", "FAILED")
ANCHOR_ATTRIBUTES = {"ErrorCode": ("INDICATES", "FIXED_BY"), "Model": ("BELONGS_TO",)}

LOCAL_SYSTEM = (
    "Ты ассистент сервисной службы компании «ПолярТех». Отвечай на вопрос только по пронумерованным фактам "
    "из графа знаний.\n"
    "Как читать факты:\n"
    "A -INDICATES-> B: код ошибки A указывает на отказ узла B\n"
    "A -FIXED_BY-> B: ошибка A устраняется по регламенту B\n"
    "A -BELONGS_TO-> B: модель A входит в линейку B\n"
    "A -HAS_PART-> B: в модели A установлена деталь B\n"
    "A -IS_A-> B: деталь A является узлом вида B\n"
    "A -REPLACED_BY-> B: деталь A снята с производства, вместо неё ставится деталь B\n"
    "A -SUPPLIED_BY-> B: деталь A поставляет поставщик B\n"
    "A -FAILED-> B: у модели A отказывал узел B, в скобках число отчётов\n"
    "Правила:\n"
    "1. Деталь для ошибки на модели ищи так: ошибка указывает на узел, нужна деталь этой модели, "
    "которая является этим узлом.\n"
    "2. Если деталь заменена, называй последнюю деталь цепочки замен: заказывают и ставят только её, "
    "и поставщик берётся у неё.\n"
    "3. Коды и названия пиши точно как в фактах. Отвечай одним-двумя предложениями.\n"
    "4. Цен и остатков на складах в фактах нет, их берут из учётной системы. Если спрашивают цену, остаток "
    "или просят оформить заказ, назови номер нужной детали, а про цену и остаток не пиши ничего.\n"
    "5. Если фактов для ответа не хватает, напиши: «в базе знаний не найдено»."
)

MAP_SYSTEM = (
    "Ты проверяешь, отвечает ли сводка одной группы сущностей графа знаний на вопрос диспетчера. "
    "Верни JSON с полями answer и score. answer – частичный ответ только по этой сводке: полное предложение, "
    "в котором названо, о какой линейке или модели речь, и приведены найденные данные. "
    "score – полезность ответа от 0 до 10.\n"
    "Если в сводке нет данных именно о том, о чём спрашивают (другая линейка, другие модели, нет нужных чисел), "
    'верни {"answer": "", "score": 0}.\n'
    "Числа, коды и названия переноси из сводки без изменений, ничего не додумывай."
)

REDUCE_SYSTEM = (
    "Ты ассистент сервисной службы компании «ПолярТех». Ниже частичные ответы на вопрос диспетчера, "
    "полученные по сводкам разных групп графа знаний, с оценкой полезности от 1 до 10. "
    "Каждый частичный ответ уже проверен и отвечает на вопрос по своей части данных. "
    "Объедини их в один итоговый ответ в одном-трёх предложениях: опирайся на ответы с большей оценкой, "
    "числа, коды и названия переноси без изменений, ничего не добавляй от себя. "
    "Если частичный ответ один, перескажи его как итоговый."
)
STRONG_SCORE = 7
ERP_QUESTION = re.compile(
    r"сколько\s+(?:\S+\s+){0,2}стоит|цен[аеуы]|стоимост|почём|почем|склад|остат|в наличии|сколько штук|заказ|закаж"
)
ERP_NOTE = "Цены, остатка и заказа в фактах нет, их не ищи. Назови номер детали, о которой спрашивают."


class _Partial(BaseModel):
    answer: str
    score: int


def _name(graph: nx.DiGraph, node: str) -> str:
    return graph.nodes[node].get("name", node.split(":", 1)[-1])


def _kind(graph: nx.DiGraph, node: str) -> str:
    return graph.nodes[node].get("type", node.split(":", 1)[0])


def _order(graph: nx.DiGraph, edge: tuple[str, str]) -> tuple[int, str, str]:
    kind = graph.edges[edge]["type"]
    return (TYPE_ORDER.index(kind) if kind in TYPE_ORDER else len(TYPE_ORDER), *edge)


def _incident(graph: nx.DiGraph, node: str) -> list[tuple[str, str]]:
    return sorted([*graph.out_edges(node), *graph.in_edges(node)], key=lambda edge: _order(graph, edge))


def _outgoing(graph: nx.DiGraph, node: str, kinds: tuple[str, ...]) -> list[tuple[str, str]]:
    return [edge for edge in sorted(graph.out_edges(node)) if graph.edges[edge]["type"] in kinds]


def _incoming(graph: nx.DiGraph, node: str, kinds: tuple[str, ...]) -> list[tuple[str, str]]:
    return [edge for edge in sorted(graph.in_edges(node)) if graph.edges[edge]["type"] in kinds]


def _earlier_edges(graph: nx.DiGraph, part: str) -> list[tuple[str, str]]:
    edges, seen, queue = [], {part}, [part]
    while queue:
        for edge in _incoming(graph, queue.pop(), ("REPLACED_BY",)):
            if edge[0] not in seen:
                seen.add(edge[0])
                queue.append(edge[0])
                edges += [edge, *_incoming(graph, edge[0], ("HAS_PART",))]
    return edges


def _part_edges(graph: nx.DiGraph, part: str) -> list[tuple[str, str]]:
    chain = replacement_chain(graph, part)
    edges = list(zip(chain, chain[1:], strict=False))
    for item in chain:
        edges += _outgoing(graph, item, ("IS_A",))
    return edges + _outgoing(graph, chain[-1], ("SUPPLIED_BY",))


def _path_edges(graph: nx.DiGraph, anchors: list[str]) -> list[tuple[str, str]]:
    undirected = graph.to_undirected(as_view=True)
    edges = []
    for source, target in combinations(anchors, 2):
        about_model = "Model" in (_kind(graph, source), _kind(graph, target))
        for path in nx.all_simple_paths(undirected, source, target, cutoff=MAX_PATH_EDGES):
            # Вопрос про одну модель: обход через соседнюю модель приносит только чужие детали и отказы.
            if about_model and any(_kind(graph, node) == "Model" for node in path[1:-1]):
                continue
            for a, b in zip(path, path[1:], strict=False):
                edges += [edge for edge in ((a, b), (b, a)) if graph.has_edge(*edge)]
    return edges


def _neighbourhood_edges(graph: nx.DiGraph, anchor: str) -> list[tuple[str, str]]:
    is_part = _kind(graph, anchor) == "Part"
    edges = _part_edges(graph, anchor) if is_part else []
    edges += _incident(graph, anchor)
    # Деталь из середины или конца цепочки замен: модели, где она стоит, записаны у первой детали цепочки.
    edges += _earlier_edges(graph, anchor) if is_part else []
    neighbours = {node for edge in edges for node in edge} - {anchor}
    # Сначала соседи с малой степенью: через них лежат конкретные факты, а не весь граф.
    for neighbour in sorted(neighbours, key=lambda node: (graph.degree(node), node)):
        edges += _incident(graph, neighbour)
    return edges


def _select_edges(graph: nx.DiGraph, anchors: list[str]) -> list[tuple[str, str]]:
    edges = _path_edges(graph, anchors) if len(anchors) > 1 else []
    if edges:
        for anchor in anchors:
            edges += _outgoing(graph, anchor, ANCHOR_ATTRIBUTES.get(_kind(graph, anchor), ()))
        parts = [node for edge in edges for node in edge if _kind(graph, node) == "Part"]
        parts += [anchor for anchor in anchors if _kind(graph, anchor) == "Part"]
        for part in dict.fromkeys(parts):
            edges += _part_edges(graph, part)
        return sorted(dict.fromkeys(edges), key=lambda edge: _order(graph, edge))
    for anchor in anchors:
        edges += list(dict.fromkeys(_neighbourhood_edges(graph, anchor)))[:MAX_NEIGHBOURHOOD_FACTS]
    return list(dict.fromkeys(edges))


def _fact(graph: nx.DiGraph, edge: tuple[str, str]) -> str:
    data = graph.edges[edge]
    text = f"{_name(graph, edge[0])} -{data['type']}-> {_name(graph, edge[1])}"
    return f"{text} (отчётов: {data['weight']})" if data["type"] == "FAILED" else text


def _within_budget(graph: nx.DiGraph, edges: list[tuple[str, str]]) -> list[tuple[str, str]]:
    kept, used = [], 0
    for edge in edges:
        used += len(_fact(graph, edge)) + 5
        if used > MAX_FACT_CHARS:
            break
        kept.append(edge)
    return kept


def _replacement_chains(graph: nx.DiGraph, edges: list[tuple[str, str]]) -> list[list[str]]:
    replaced = [edge for edge in edges if graph.edges[edge]["type"] == "REPLACED_BY"]
    targets = {target for _, target in replaced}
    starts = dict.fromkeys(source for source, _ in replaced if source not in targets)
    return [replacement_chain(graph, start) for start in starts]


def _sources(graph: nx.DiGraph, edges: list[tuple[str, str]]) -> list[str]:
    chunks = [chunk for edge in edges for chunk in graph.edges[edge].get("sources", [])]
    return list(dict.fromkeys(chunk.split("#")[0] for chunk in chunks))


def _told(text: str, vocabulary: dict[str, list[str]]) -> set:
    numbers = re.findall(r"(?<![\w-])\d+(?![\w-])", text)
    return {*find_codes(text), *exact_names(text, vocabulary, inflected=True), *numbers}


def _refused(text: str, question: str, vocabulary: dict[str, list[str]]) -> bool:
    if "не найдено" not in text.lower():
        return not text
    # Отказ по части вопроса отказом не считается: ответ назвал сущность или число, которых в вопросе не было.
    return not (_told(text, vocabulary) - _told(question, vocabulary))


def _without_gaps(text: str, question: str, vocabulary: dict[str, list[str]]) -> str:
    asked = _told(question, vocabulary)
    kept = []
    for sentence in re.split(r"(?<=[.!?])\s+", text):
        if "не найдено" in sentence.lower():
            clauses = [
                clause
                for clause in re.split(r"[,;]\s*", sentence.rstrip(".!? "))
                if "не найдено" not in clause.lower() or _told(clause, vocabulary) - asked
            ]
            sentence = ", ".join(clauses) + "." if clauses else ""
        if sentence:
            kept.append(sentence)
    return " ".join(kept) or text


def local_search(question: str, kb: KnowledgeBase, llm: LLMClient) -> Answer:
    """Отвечает на вопрос о конкретных сущностях по фактам из графа.

    Опорные сущности ищутся без модели: коды через `find_codes`, названия через `find_names`.
    При двух и более опорных сущностях берутся факты на путях длиной до трёх связей между ними
    и цепочки `REPLACED_BY` от деталей на этих путях. При одной берётся окрестность на глубину
    до двух связей. Модель получает пронумерованный список фактов и отвечает только по нему.
    Если в вопросе есть код, которого нет в графе, или фактов нет, возвращается
    `Answer(..., refused=True)` без вызова модели.
    """
    graph = kb.graph
    codes = [f"{code_type(code)}:{code}" for code in find_codes(question)]
    names = [f"{kind}:{name}" for kind, name in exact_names(question, kb.vocabulary, inflected=True)]
    if any(node not in graph for node in codes):
        return Answer(REFUSAL, refused=True)
    anchors = [node for node in dict.fromkeys(codes + names) if node in graph]
    edges = _within_budget(graph, _select_edges(graph, anchors)) if anchors else []
    if not edges:
        return Answer(REFUSAL, refused=True)
    chains = _replacement_chains(graph, edges)
    for chain in chains:
        edges += [edge for edge in zip(chain, chain[1:], strict=False) if edge not in edges]
    facts = [_fact(graph, edge) for edge in edges]
    prompt = "Факты:\n" + "\n".join(f"{number}. {fact}" for number, fact in enumerate(facts, start=1))
    if chains:
        notes = [f"{_name(graph, c[0])} снята с производства, актуальная деталь {_name(graph, c[-1])}" for c in chains]
        prompt += "\n\nЗамены деталей: " + "; ".join(notes) + "."
    prompt += f"\n\nВопрос: {question}"
    if ERP_QUESTION.search(question.lower()):
        prompt += f"\n{ERP_NOTE}"
    reply = llm.chat(
        [{"role": "system", "content": LOCAL_SYSTEM}, {"role": "user", "content": prompt}],
        max_tokens=400,
    )
    text = reply.content.strip()
    if _refused(text, question, kb.vocabulary):
        return Answer(text or REFUSAL, refused=True)
    text = _without_gaps(text, question, kb.vocabulary)
    mentioned = set(find_codes(text))
    for chain in chains:
        old, new = _name(graph, chain[0]), _name(graph, chain[-1])
        if mentioned & {_name(graph, part) for part in chain[:-1]} and new not in mentioned:
            text += f" Деталь {old} снята с производства, актуальная замена: {new}."
    named = _mentioned(f"{question} {text}", kb.vocabulary)
    ranked = sorted(edges, key=lambda edge: -sum(node in named for node in edge))
    return Answer(text, sources=_sources(graph, ranked), facts=facts)


def _mentioned(text: str, vocabulary: dict[str, list[str]]) -> set[str]:
    codes = {f"{code_type(code)}:{code}" for code in find_codes(text)}
    return codes | {f"{kind}:{name}" for kind, name in exact_names(text, vocabulary, inflected=True)}


def _global_sources(graph: nx.DiGraph, useful: list[Community], text: str, vocabulary: dict) -> list[str]:
    mentioned = _mentioned(text, vocabulary)
    anchors = sorted(node for node in mentioned if node in graph)
    direct = _sources(graph, _within_budget(graph, _select_edges(graph, anchors))) if anchors else []
    members = {node for community in useful for node in community.nodes if node in graph}
    focus = (mentioned & members) or members
    counts: Counter = Counter()
    for source, target, data in graph.edges(data=True):
        if (source in focus or target in focus) and source in members and target in members:
            counts.update(chunk.split("#")[0] for chunk in data.get("sources", []))
    ranked = [doc for doc, _ in sorted(counts.items(), key=lambda item: (-item[1], item[0]))[:MAX_GLOBAL_SOURCES]]
    return list(dict.fromkeys(direct + ranked))


def global_search(question: str, kb: KnowledgeBase, llm: LLMClient) -> Answer:
    """Отвечает на обзорный вопрос по сводкам сообществ в два шага.

    Шаг map: для каждой сводки модель даёт частичный ответ и оценку полезности от 0 до 10.
    Шаг reduce: частичные ответы с оценкой выше 0 объединяются в итоговый ответ.
    Если таких ответов нет, возвращается `Answer(..., refused=True)`.
    """
    if any(f"{code_type(code)}:{code}" not in kb.graph for code in find_codes(question)):
        return Answer(REFUSAL, refused=True)
    partials: list[tuple[int, Community, str]] = []
    for community in kb.communities:
        if not community.summary.strip():
            continue
        reply = llm.chat(
            [
                {"role": "system", "content": MAP_SYSTEM},
                {"role": "user", "content": f"Сводка:\n{community.summary}\n\nВопрос: {question}"},
            ],
            json_schema=MAP_SCHEMA,
            max_tokens=300,
        )
        try:
            partial = _Partial.model_validate_json(reply.content.strip())
        except ValidationError:
            continue
        if partial.score > 0 and partial.answer.strip():
            partials.append((partial.score, community, partial.answer.strip()))
    if not partials:
        return Answer(REFUSAL, refused=True)
    partials.sort(key=lambda item: (-item[0], item[1].community_id))
    listed = "\n".join(f"- (оценка {score}) {answer}" for score, _, answer in partials)
    reply = llm.chat(
        [
            {"role": "system", "content": REDUCE_SYSTEM},
            {"role": "user", "content": f"Частичные ответы:\n{listed}\n\nВопрос: {question}"},
        ],
        max_tokens=400,
    )
    text = reply.content.strip()
    if not text or (_refused(text, question, kb.vocabulary) and partials[0][0] >= STRONG_SCORE):
        text = partials[0][2]
    if _refused(text, question, kb.vocabulary):
        return Answer(text or REFUSAL, refused=True)
    useful = [community for _, community, _ in partials]
    return Answer(text, sources=_global_sources(kb.graph, useful, f"{question} {text}", kb.vocabulary))
