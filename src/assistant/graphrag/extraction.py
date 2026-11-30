"""Извлечение сущностей и связей из чанка. Требование FR-1."""

import json

from pydantic import BaseModel, ValidationError

from assistant.graphrag.naming import exact_names
from assistant.infra.config import vocabulary
from assistant.infra.grounding import CODE_TYPES, code_type, find_codes
from assistant.infra.llm import LLMClient
from assistant.infra.schemas import EXTRACTION_SCHEMA, Chunk, Entity, ExtractionResult, Relation

MAX_TOKENS = 2400
SAME_LINE_RELATIONS = ("IS_A", "SUPPLIED_BY")

SYSTEM = """Ты извлекаешь граф знаний из сервисных документов компании «ПолярТех».
Верни JSON с полями entities и relations. Бери только то, что прямо сказано в тексте.

Типы сущностей:
- ProductLine: линейка оборудования, например Арктика
- Model: код модели, например AR-210
- Component: вид узла строчными буквами, например пусковое реле
- Part: номер детали, например P-1042 или P-1042B
- ErrorCode: код ошибки, например E-17
- Procedure: номер регламента, например SP-104
- Supplier: поставщик, например ХолодКомплект

Типы связей. Направление всегда от subject к object:
- BELONGS_TO: Model -> ProductLine. Модель входит в линейку.
- HAS_PART: Model -> Part. В модели установлена деталь.
- IS_A: Part -> Component. Деталь является узлом этого вида.
- SUPPLIED_BY: Part -> Supplier. Деталь поставляет поставщик.
- INDICATES: ErrorCode -> Component. Код ошибки указывает на отказ узла.
- FIXED_BY: ErrorCode -> Procedure. Ошибка устраняется по регламенту.
- REPLACED_BY: Part -> Part. subject – старая деталь, снятая с производства, object – новая деталь вместо неё.
- FAILED: Model -> Component. Только в отчёте о выезде: у модели отказал узел.

Правила:
1. Коды пиши в виде AR-210, P-1042B, E-17, SP-104. Названия бери из списка «Названия в тексте».
2. Номера бюллетеней (SB-2025-03) и отчётов (R-2025-017) – имена документов, сущностями они не являются.
3. Каждая строка списка узлов в руководстве «узел – деталь P-..., поставщик «...»» даёт ровно три связи: \
HAS_PART от модели из заголовка к детали, IS_A от детали к узлу, SUPPLIED_BY от детали к поставщику. \
Пройди по всем строкам списка и ни одной связи HAS_PART не пропусти.
4. Строка «E-.. – ..., отказ узла «...»» в руководстве даёт только INDICATES. FAILED в руководстве не бывает.
5. Отчёт о выезде даёт FAILED от модели к отказавшему узлу и INDICATES от кода ошибки к этому узлу.
6. REPLACED_BY есть только там, где сказано, что деталь снята с производства и вместо неё ставится другая.
7. В entities перечисли сущности, которые участвуют в связях. Если связей в тексте нет, верни пустые списки."""

# Пример подбирается по виду документа: все четыре сразу не помещаются в окно модели вместе с ответом.
EXAMPLES = {
    "бюллетень": (
        "# Сервисный бюллетень SB-2024-91\n\nДеталь P-9001 (реле протока) снята с производства. "
        "Вместо неё устанавливается деталь P-9001B.\n\nПоставщик детали P-9001B – «ГидроТех».",
        [
            ("Part", "P-9001", "REPLACED_BY", "Part", "P-9001B"),
            ("Part", "P-9001", "IS_A", "Component", "реле протока"),
            ("Part", "P-9001B", "IS_A", "Component", "реле протока"),
            ("Part", "P-9001B", "SUPPLIED_BY", "Supplier", "ГидроТех"),
        ],
    ),
    "отчёт": (
        "# Отчёт о выезде R-2024-901\n\nОборудование: чиллер gs 900. На панели горел код Е-90, "
        "нет сигнала протока.\n\nДиагностика показала отказ узла: реле протока.",
        [
            ("Model", "GS-900", "FAILED", "Component", "реле протока"),
            ("ErrorCode", "E-90", "INDICATES", "Component", "реле протока"),
        ],
    ),
    "руководство": (
        "# Руководство по эксплуатации: витрина AR-900\n\nВитрина AR-900 входит в линейку «Арктика».\n\n"
        "## Состав узлов\n\n- компрессор – деталь P-9010, поставщик «КомпрессорМаш»\n"
        "- контроллер – деталь P-9022, поставщик «АвтоматикаСевер»\n\n"
        "## Коды ошибок\n\n- E-91 – компрессор не запускается, отказ узла «компрессор»",
        [
            ("Model", "AR-900", "BELONGS_TO", "ProductLine", "Арктика"),
            ("Model", "AR-900", "HAS_PART", "Part", "P-9010"),
            ("Part", "P-9010", "IS_A", "Component", "компрессор"),
            ("Part", "P-9010", "SUPPLIED_BY", "Supplier", "КомпрессорМаш"),
            ("Model", "AR-900", "HAS_PART", "Part", "P-9022"),
            ("Part", "P-9022", "IS_A", "Component", "контроллер"),
            ("Part", "P-9022", "SUPPLIED_BY", "Supplier", "АвтоматикаСевер"),
            ("ErrorCode", "E-91", "INDICATES", "Component", "компрессор"),
        ],
    ),
    "регламент": (
        "# Регламент SP-900: Замена реле протока\n\nРегламент SP-900 применяется при ошибке E-90. "
        "Ошибка E-90 указывает на отказ узла «реле протока».",
        [
            ("ErrorCode", "E-90", "FIXED_BY", "Procedure", "SP-900"),
            ("ErrorCode", "E-90", "INDICATES", "Component", "реле протока"),
        ],
    ),
}

RETRY = "Ответ не разобран. Верни один JSON-объект с полями entities и relations строго по схеме, без пояснений."


class _EntityOut(BaseModel):
    type: str
    name: str


class _RelationOut(BaseModel):
    subject_type: str
    subject: str
    type: str
    object_type: str
    object: str


class _Reply(BaseModel):
    entities: list[_EntityOut]
    relations: list[_RelationOut]


def _parse(content: str) -> _Reply | None:
    start, end = content.find("{"), content.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        return _Reply.model_validate_json(content[start : end + 1])
    except ValidationError:
        return None


def _example(text: str, triples: list[tuple[str, str, str, str, str]]) -> str:
    ends = dict.fromkeys(end for st, s, _, ot, o in triples for end in ((st, s), (ot, o)))
    answer = {
        "entities": [{"type": kind, "name": name} for kind, name in ends],
        "relations": [
            {"subject_type": st, "subject": s, "type": kind, "object_type": ot, "object": o}
            for st, s, kind, ot, o in triples
        ],
    }
    return f"Текст:\n{text}\nОтвет:\n{json.dumps(answer, ensure_ascii=False)}"


def _title(chunk: Chunk) -> str:
    return chunk.text.splitlines()[0].lower() if chunk.text else ""


def _system_message(chunk: Chunk) -> str:
    chosen = [example for kind, example in EXAMPLES.items() if kind in _title(chunk)] or list(EXAMPLES.values())
    return "\n\n".join([SYSTEM, *(f"Пример.\n{_example(*example)}" for example in chosen)])


def _user_message(chunk: Chunk, codes: list[str], names: list[tuple[str, str]]) -> str:
    listed = ", ".join(f"{name} ({kind})" for kind, name in names) or "нет"
    return f"Коды в тексте: {', '.join(codes) or 'нет'}\nНазвания в тексте: {listed}\n\nТекст:\n{chunk.text}\nОтвет:"


def _ask(chunk: Chunk, llm: LLMClient, codes: list[str], names: list[tuple[str, str]]) -> _Reply | None:
    messages = [
        {"role": "system", "content": _system_message(chunk)},
        {"role": "user", "content": _user_message(chunk, codes, names)},
    ]
    first = llm.chat(messages, json_schema=EXTRACTION_SCHEMA, max_tokens=MAX_TOKENS)
    parsed = _parse(first.content)
    if parsed is not None:
        return parsed
    # Запрос повтора отличается от первого: одинаковый запрос вернул бы тот же ответ из кеша.
    retry = [*messages, {"role": "assistant", "content": first.content[:500]}, {"role": "user", "content": RETRY}]
    return _parse(llm.chat(retry, json_schema=EXTRACTION_SCHEMA, max_tokens=MAX_TOKENS).content)


def _ground(
    kind: str, raw: str, codes: set[str], names: set[tuple[str, str]], vocab: dict[str, list[str]]
) -> Entity | None:
    found = find_codes(raw)
    if found:
        code = found[0]
        return Entity(code_type(code), code) if len(found) == 1 and code in codes else None
    named = exact_names(raw, vocab)
    if len(named) != 1 or named[0] not in names:
        return None
    return Entity(*named[0])


def _mentions(line: str, entity: Entity, vocab: dict[str, list[str]]) -> bool:
    if entity.type in CODE_TYPES:
        return entity.name in find_codes(line)
    return (entity.type, entity.name) in exact_names(line, vocab)


def _same_line(text: str, relation: Relation, vocab: dict[str, list[str]]) -> bool:
    return any(
        _mentions(line, relation.subject, vocab) and _mentions(line, relation.object, vocab)
        for line in text.splitlines()
    )


def _confirmed(chunk: Chunk, relation: Relation, vocab: dict[str, list[str]]) -> bool:
    in_report = "отчёт" in _title(chunk)
    if relation.type == "FAILED":
        return in_report
    # В списках модель иногда берёт значение с соседней строки. В отчёте код ошибки и узел стоят в разных абзацах.
    if relation.type in SAME_LINE_RELATIONS or (relation.type == "INDICATES" and not in_report):
        return _same_line(chunk.text, relation, vocab)
    return True


def extract_chunk(chunk: Chunk, llm: LLMClient) -> ExtractionResult:
    """Возвращает сущности и связи чанка строго по схеме графа.

    Модель вызывается через `llm.chat(..., json_schema=EXTRACTION_SCHEMA)`. Запрос описывает схему
    с направлением каждой связи и содержит хотя бы один пример. Всё, что не подтверждается текстом,
    отбрасывается и считается в `dropped`: код, которого нет в чанке, название не из словаря,
    связь с отброшенным концом. Пригодятся `find_codes` и `canonical_name` из `assistant.infra.grounding`.
    Функция не падает ни на каком ответе модели: одна повторная попытка, затем пустой результат.
    """
    vocab = vocabulary()
    codes = find_codes(chunk.text)
    names = exact_names(chunk.text, vocab)
    result = ExtractionResult(chunk.chunk_id, chunk.doc_id)
    reply = _ask(chunk, llm, codes, names)
    if reply is None:
        return result
    known_codes, known_names = set(codes), set(names)
    entities: dict[str, Entity] = {}
    for item in reply.entities:
        entity = _ground(item.type, item.name, known_codes, known_names, vocab)
        if entity is None:
            result.dropped += 1
        else:
            entities[entity.node_id] = entity
    relations: dict[tuple[str, str, str], Relation] = {}
    for item in reply.relations:
        subject = _ground(item.subject_type, item.subject, known_codes, known_names, vocab)
        target = _ground(item.object_type, item.object, known_codes, known_names, vocab)
        relation = None
        if subject and target and subject != target:
            relation = Relation(subject, item.type, target)
            if not relation.matches_schema():
                flipped = Relation(target, item.type, subject)
                relation = flipped if flipped.matches_schema() else None
        if relation and not _confirmed(chunk, relation, vocab):
            relation = None
        if relation is None:
            result.dropped += 1
            continue
        relations[(relation.subject.node_id, relation.type, relation.object.node_id)] = relation
        entities.setdefault(relation.subject.node_id, relation.subject)
        entities.setdefault(relation.object.node_id, relation.object)
    if not relations:
        result.dropped += len(entities)
        entities = {}
    result.entities = list(entities.values())
    result.relations = list(relations.values())
    return result
