"""Инструменты агента. Требование FR-6."""

from collections.abc import Callable

from assistant.graphrag.search import global_search, local_search
from assistant.infra.erp_client import ErpClient, ErpNotFound, ErpRejected
from assistant.infra.grounding import code_type, normalize_code
from assistant.infra.llm import LLMClient
from assistant.infra.schemas import KnowledgeBase

WAREHOUSES = ["Москва", "Санкт-Петербург", "Казань", "Новосибирск"]
WAREHOUSE_STEMS = {
    "москв": "Москва",
    "петербург": "Санкт-Петербург",
    "спб": "Санкт-Петербург",
    "питер": "Санкт-Петербург",
    "казан": "Казань",
    "новосиб": "Новосибирск",
}

_PART = {"type": "string", "description": "Номер детали вида P-1042 или P-1042B"}
_WAREHOUSE = {"type": "string", "enum": WAREHOUSES, "description": "Склад"}
_QUESTION = {"type": "string", "description": "Вопрос пользователя целиком, со всеми кодами моделей, ошибок и деталей"}


def _schema(name: str, description: str, properties: dict, required: list[str]) -> dict:
    parameters = {"type": "object", "properties": properties, "required": required}
    return {"type": "function", "function": {"name": name, "description": description, "parameters": parameters}}


TOOL_SCHEMAS: list[dict] = [
    _schema(
        "search_knowledge",
        "Поиск по документам: какой узел отказал при ошибке, какая деталь стоит в модели, чем она заменена, "
        "кто её поставляет, по какому регламенту устраняют ошибку. Возвращает номер актуальной детали.",
        {"question": _QUESTION},
        ["question"],
    ),
    _schema(
        "summarize_topic",
        "Обзор по всему корпусу: какой узел или модель отказывает чаще, какие детали линейки сняты с производства.",
        {"question": _QUESTION},
        ["question"],
    ),
    _schema(
        "check_stock",
        "Остаток детали на складе по данным ERP.",
        {"part_id": _PART, "warehouse": _WAREHOUSE},
        ["part_id", "warehouse"],
    ),
    _schema("get_price", "Цена детали в рублях по данным ERP.", {"part_id": _PART}, ["part_id"]),
    _schema(
        "create_service_order",
        "Заказ детали. Вызывается, только если пользователь просит оформить заказ и сам назвал количество.",
        {
            "part_id": _PART,
            "warehouse": _WAREHOUSE,
            "qty": {"type": "integer", "minimum": 1, "description": "Количество, названное пользователем"},
            "model": {"type": "string", "description": "Код модели оборудования вида AR-210"},
        },
        ["part_id", "warehouse", "qty", "model"],
    ),
]

PARAMETERS = {schema["function"]["name"]: schema["function"]["parameters"] for schema in TOOL_SCHEMAS}


def _code(value, kind: str) -> str | None:
    code = normalize_code(value) if isinstance(value, str) else None
    return code if code and code_type(code) == kind else None


def _warehouse(value) -> str | None:
    if not isinstance(value, str):
        return None
    lowered = value.strip().lower()
    for stem, warehouse in WAREHOUSE_STEMS.items():
        if lowered == warehouse.lower() or (stem in lowered and len(lowered) <= len(warehouse) + 3):
            return warehouse
    return None


def named_warehouses(text: str) -> set[str]:
    lowered = text.lower()
    return {warehouse for stem, warehouse in WAREHOUSE_STEMS.items() if stem in lowered}


def _quantity(value) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    if isinstance(value, str) and value.strip().isdigit():
        value = int(value.strip())
    return value if isinstance(value, int) else None


_CLEANERS = {
    "part_id": lambda value: _code(value, "Part"),
    "model": lambda value: _code(value, "Model"),
    "warehouse": _warehouse,
    "qty": _quantity,
}


def normalize_arguments(name: str, arguments: dict) -> dict:
    cleaned = {}
    for key in PARAMETERS[name]["properties"]:
        if arguments.get(key) is not None:
            value = _CLEANERS.get(key, lambda item: None)(arguments[key])
            cleaned[key] = arguments[key] if value is None else value
    return cleaned


def validate_arguments(name: str, arguments: dict) -> str | None:
    missing = [key for key in PARAMETERS[name]["required"] if key not in arguments]
    if missing:
        return f"не хватает аргументов: {', '.join(missing)}"
    if "question" in arguments and not (isinstance(arguments["question"], str) and arguments["question"].strip()):
        return "question должен быть непустой строкой"
    if "part_id" in arguments and _code(arguments["part_id"], "Part") != arguments["part_id"]:
        return f"номер детали должен иметь вид P-1042 или P-1042B, получено: {arguments['part_id']!r}"
    if "warehouse" in arguments and arguments["warehouse"] not in WAREHOUSES:
        return f"неизвестный склад {arguments['warehouse']!r}, допустимые: {', '.join(WAREHOUSES)}"
    if "qty" in arguments and not (_quantity(arguments["qty"]) == arguments["qty"] and arguments["qty"] > 0):
        return f"количество должно быть целым числом больше нуля, получено: {arguments['qty']!r}"
    if "model" in arguments and _code(arguments["model"], "Model") != arguments["model"]:
        return f"код модели должен иметь вид AR-210, получено: {arguments['model']!r}"
    return None


def _erp(name: str, action: Callable[..., dict], **raw) -> dict:
    arguments = normalize_arguments(name, raw)
    error = validate_arguments(name, arguments)
    if error:
        return {"error": error, "kind": "invalid"}
    try:
        return action(**arguments)
    except ErpNotFound as exc:
        return {"error": f"в ERP нет данных: {exc}", "kind": "not_found"}
    except ErpRejected as exc:
        return {"error": f"ERP отклонила запрос: {exc}", "kind": "rejected"}


def build_tools(kb: KnowledgeBase, llm: LLMClient, erp: ErpClient) -> dict[str, Callable[..., dict]]:
    """Словарь «имя инструмента -> функция». Каждая функция возвращает словарь.

    Функция проверяет свои аргументы до обращения к ERP: склад из списка, номер детали вида P-1042
    или P-1042B, количество больше нуля. При ошибке возвращает {"error": "..."} и ничего не выполняет.
    `ErpNotFound` и `ErpRejected` превращаются в {"error": "..."} с разным текстом, чтобы исходы
    оставались различимыми. `ErpUnavailable` передаётся дальше: повторы делает агент (FR-8).
    """

    def search_knowledge(question: str) -> dict:
        answer = local_search(question, kb, llm)
        return {"answer": answer.text, "facts": answer.facts, "sources": answer.sources, "refused": answer.refused}

    def summarize_topic(question: str) -> dict:
        answer = global_search(question, kb, llm)
        return {"answer": answer.text, "sources": answer.sources, "refused": answer.refused}

    def check_stock(part_id=None, warehouse=None) -> dict:
        return _erp("check_stock", erp.get_stock, part_id=part_id, warehouse=warehouse)

    def get_price(part_id=None) -> dict:
        return _erp("get_price", erp.get_price, part_id=part_id)

    def create_service_order(part_id=None, warehouse=None, qty=None, model=None) -> dict:
        return _erp(
            "create_service_order", erp.create_order, part_id=part_id, warehouse=warehouse, qty=qty, model=model
        )

    return {
        "search_knowledge": search_knowledge,
        "summarize_topic": summarize_topic,
        "check_stock": check_stock,
        "get_price": get_price,
        "create_service_order": create_service_order,
    }
