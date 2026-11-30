"""Сообщества графа и их сводки. Требование FR-3."""

import re
from collections import Counter

import networkx as nx

from assistant.infra.grounding import find_codes
from assistant.infra.llm import LLMClient
from assistant.infra.schemas import Community

SEED = 7
RESOLUTION = 0.5
MAX_WORDS = 150

CLAIM_STEMS = ("снят", "заменен", "отказ", "чаще", "больше всего")
NAMED = ("ProductLine", "Component", "Supplier")

SYSTEM = (
    "Ты редактор справки для диспетчера сервисной службы «ПолярТех». Перепиши факты об одной группе связанных "
    "сущностей графа знаний связным текстом не длиннее 120 слов. Каждое число, код и название перенеси "
    "без изменений. Ничего не добавляй, не обобщай и не делай выводов, которых нет в фактах. "
    "Коды моделей и деталей не пропускай. Пиши без списков и заголовков."
)


def detect_communities(graph: nx.DiGraph) -> list[Community]:
    """Разбивает узлы на сообщества алгоритмом Лувена с фиксированным `seed`.

    Каждый узел входит ровно в одно сообщество. Поле `summary` здесь остаётся пустым.
    """
    undirected = nx.Graph()
    undirected.add_nodes_from(sorted(graph.nodes))
    for source, target, data in sorted(graph.edges(data=True), key=lambda edge: edge[:2]):
        weight = data.get("weight", 1)
        if undirected.has_edge(source, target):
            undirected[source][target]["weight"] += weight
        else:
            undirected.add_edge(source, target, weight=weight)
    isolated = sorted(nx.isolates(undirected))
    undirected.remove_nodes_from(isolated)
    groups = nx.community.louvain_communities(undirected, weight="weight", resolution=RESOLUTION, seed=SEED)
    ordered = sorted((sorted(group) for group in groups), key=lambda nodes: (-len(nodes), nodes))
    # Узлы без связей Лувен оставил бы поодиночке, и каждый стоил бы вызова модели на сводку и на вопрос.
    ordered += [isolated] if isolated else []
    return [Community(number, nodes) for number, nodes in enumerate(ordered)]


def _name(graph: nx.DiGraph, node: str) -> str:
    return graph.nodes[node].get("name", node.split(":", 1)[-1])


def _out(graph: nx.DiGraph, node: str, kind: str) -> list[tuple[str, int]]:
    return sorted(
        (target, data.get("weight", 1))
        for _, target, data in graph.out_edges(node, data=True)
        if data.get("type") == kind
    )


def _in(graph: nx.DiGraph, node: str, kind: str) -> list[tuple[str, int]]:
    return sorted(
        (source, data.get("weight", 1))
        for source, _, data in graph.in_edges(node, data=True)
        if data.get("type") == kind
    )


def _ranked(counter: Counter, graph: nx.DiGraph) -> str:
    ordered = sorted(counter.items(), key=lambda item: (-item[1], item[0]))
    return ", ".join(f"{_name(graph, node)} – {count}" for node, count in ordered)


def _leaders(counter: Counter, graph: nx.DiGraph) -> tuple[str, int]:
    top = max(counter.values())
    return " и ".join(_name(graph, node) for node in sorted(counter) if counter[node] == top), top


def replacement_chain(graph: nx.DiGraph, part: str) -> list[str]:
    chain = [part]
    while True:
        following = [target for target, _ in _out(graph, chain[-1], "REPLACED_BY") if target not in chain]
        if not following:
            return chain
        chain.append(following[0])


def _failure_facts(graph: nx.DiGraph, models: list[str], scope: str) -> list[str]:
    by_component, by_model = Counter(), Counter()
    for model in models:
        for component, weight in _out(graph, model, "FAILED"):
            by_component[component] += weight
            by_model[model] += weight
    if not by_component:
        return [f"Отчётов об отказах {scope} нет."]
    component, component_count = _leaders(by_component, graph)
    model, model_count = _leaders(by_model, graph)
    return [
        f"Отказы {scope} по узлам, число отчётов: {_ranked(by_component, graph)}. "
        f"Чаще всего отказывает узел {component}: {component_count}.",
        f"Отказы {scope} по моделям, число отчётов: {_ranked(by_model, graph)}. "
        f"Больше всего отказов у модели {model}: {model_count}.",
    ]


def _discontinued_facts(graph: nx.DiGraph, models: list[str], scope: str) -> list[str]:
    parts = sorted({part for model in models for part, _ in _out(graph, model, "HAS_PART")})
    chains = [replacement_chain(graph, part) for part in parts]
    replaced = [chain for chain in chains if len(chain) > 1]
    if not replaced:
        return [f"Снятых с производства деталей в руководствах {scope} нет."]
    listed = ", ".join(
        f"{_name(graph, chain[0])} (заменена на {', затем на '.join(_name(graph, part) for part in chain[1:])})"
        for chain in replaced
    )
    return [f"Детали из руководств {scope}, снятые с производства: {listed}."]


def community_facts(community: Community, graph: nx.DiGraph) -> tuple[list[str], list[str]]:
    members = [node for node in community.nodes if node in graph]
    of_type = {kind: [n for n in members if graph.nodes[n].get("type") == kind] for kind in ("ProductLine", "Model")}
    facts: list[str] = []
    covered: set[str] = set()
    for line in of_type["ProductLine"]:
        models = [model for model, _ in _in(graph, line, "BELONGS_TO")]
        covered.update(models)
        scope = f"линейки «{_name(graph, line)}»"
        facts.append(f"Линейка «{_name(graph, line)}», модели: {', '.join(_name(graph, m) for m in models) or 'нет'}.")
        if models:
            facts += _failure_facts(graph, models, scope) + _discontinued_facts(graph, models, scope)
    loose = [model for model in of_type["Model"] if model not in covered]
    if loose:
        scope = f"моделей {', '.join(_name(graph, model) for model in loose)}"
        facts += _failure_facts(graph, loose, scope) + _discontinued_facts(graph, loose, scope)
    required, facts = facts, []
    components = []
    for component in (n for n in members if graph.nodes[n].get("type") == "Component"):
        errors = []
        for error, _ in _in(graph, component, "INDICATES"):
            procedures = ", ".join(_name(graph, p) for p, _ in _out(graph, error, "FIXED_BY"))
            errors.append(_name(graph, error) + (f" (регламент {procedures})" if procedures else ""))
        components.append(_name(graph, component) + (f" – {', '.join(errors)}" if errors else ""))
    if components:
        facts.append(f"Узлы группы и коды их ошибок: {'; '.join(components)}.")
    suppliers = [
        f"{_name(graph, supplier)} (деталей {len(_in(graph, supplier, 'SUPPLIED_BY'))})"
        for supplier in members
        if graph.nodes[supplier].get("type") == "Supplier"
    ]
    if suppliers:
        facts.append(f"Поставщики группы: {', '.join(suppliers)}.")
    if not required and not facts:
        facts.append("Сущности без связей в графе: " + ", ".join(_name(graph, node) for node in members[:20]) + ".")
    return required, facts


def _limit(text: str, max_words: int = MAX_WORDS) -> str:
    words = text.split()
    if len(words) <= max_words:
        return " ".join(words)
    cut = " ".join(words[:max_words])
    end = max(cut.rfind(". "), cut.rfind(".\n"))
    return cut[: end + 1] if end > len(cut) // 2 else cut


def _faithful(summary: str, facts: list[str], required: list[str], graph: nx.DiGraph) -> bool:
    source, must, lowered = " ".join(facts).lower(), " ".join(required), summary.lower()
    codes = set(find_codes(summary))
    if not summary or not codes <= set(find_codes(source)) or not set(find_codes(must)) <= codes:
        return False
    if not set(re.findall(r"\d+", summary)) <= set(re.findall(r"\d+", source)):
        return False
    names = {str(data.get("name", "")).lower() for _, data in graph.nodes(data=True) if data.get("type") in NAMED}
    if any(name in lowered and name not in source for name in names if name):
        return False
    if any((stem in lowered) != (stem in source) for stem in CLAIM_STEMS if stem in lowered or stem in must.lower()):
        return False
    pairs = re.findall(r"([^,:.;()]+?) – (\d+)", must)
    return all(re.search(re.escape(name.strip()) + r"\D{0,12}" + count + r"\b", summary) for name, count in pairs)


def summarize_community(community: Community, graph: nx.DiGraph, llm: LLMClient) -> str:
    """Сводка сообщества не длиннее 150 слов: какие сущности входят, как связаны, что встречается чаще.

    Все числа считает код по весам рёбер и передаёт модели готовыми. Модель их только формулирует.
    """
    required, optional = community_facts(community, graph)
    facts = required + optional
    reply = llm.chat(
        [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": "Факты:\n" + "\n".join(f"- {fact}" for fact in facts) + "\n\nТекст:"},
        ],
        max_tokens=500,
    )
    summary = _limit(reply.content.strip())
    return summary if _faithful(summary, facts, required, graph) else _limit(" ".join(facts))
