"""Цикл агента. Требования FR-7, FR-8, FR-9 и FR-10."""

import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field

from assistant.agent.tools import (
    PARAMETERS,
    TOOL_SCHEMAS,
    named_warehouses,
    normalize_arguments,
    validate_arguments,
)
from assistant.infra.erp_client import ErpUnavailable
from assistant.infra.grounding import code_type, find_codes, normalize_code
from assistant.infra.llm import LLMClient, LLMError, ToolCall, tool_message
from assistant.infra.schemas import AgentResult, ToolStep

REFUSAL = "В базе знаний не найдено."
ERP_FAILED = "Данные ERP получить не удалось."
NUDGE = "Ответ должен опираться на результаты инструментов. Вызови подходящий инструмент."
MAX_PUSHES = 2
PUSH_REFUSAL = (
    "Инструменты уже вернули данные, отказ неверен. Если не хватает остатка или цены, вызови check_stock "
    "или get_price, затем ответь по данным. Уже известно:"
)
PUSH_TOOL = {
    "check_stock": "Пользователь спрашивает про наличие на складе: вызови check_stock для актуальной детали.",
    "get_price": "Пользователь спрашивает цену: вызови get_price для актуальной детали.",
}
PUSH_ORDER = "Пользователь просит оформить заказ: вызови create_service_order для актуальной детали."
ASKED = {
    "check_stock": re.compile(r"склад|остат|в наличии|сколько штук"),
    "get_price": re.compile(r"сколько\s+(?:\S+\s+){0,2}стоит|цен[аеуы]|стоимост|почём|почем"),
}
ORDER_ASKED = re.compile(r"оформи|закажи|\bзаказ\b")
INTERRUPTED = "Работа прервана: исчерпан лимит шагов."
ERP_ATTEMPTS = 3
EXTRA_TURNS = 4
MAX_FACTS_FOR_MODEL = 12
KNOWLEDGE_TOOLS = ("search_knowledge", "summarize_topic")
ORDER_TOOL = "create_service_order"

SYSTEM = (
    "Ты ассистент диспетчера сервисной службы компании «ПолярТех». Отвечай только по результатам инструментов.\n"
    "Инструменты:\n"
    "- search_knowledge: факты из документов. Какой узел отказал, какая деталь стоит в модели, чем она заменена, "
    "кто поставщик, какой регламент. Цен и остатков он не знает. В question спроси про нужную деталь или факт "
    "и сохрани все коды моделей, ошибок, деталей и названия узлов из вопроса пользователя.\n"
    "- summarize_topic: обзорные вопросы по линейке или всему парку. Что отказывает чаще, у какой модели "
    "больше отказов, какие детали сняты с производства.\n"
    "- check_stock: остаток детали на складе. get_price: цена детали. Только они знают остатки и цены.\n"
    "- create_service_order: заказ детали. Вызывай, только если пользователь просит оформить заказ.\n"
    "Порядок работы:\n"
    "1. Если в вопросе нет номера детали вида P-1042, сначала вызови search_knowledge и возьми номер "
    "актуальной детали из его ответа.\n"
    "2. Если спрашивают остаток, вызови check_stock. Если спрашивают цену, вызови get_price. "
    "Номера деталей, количество и числа не придумывай.\n"
    "3. Когда данных достаточно, ответь коротко: номер детали, остаток в виде «3 шт.», цена в виде «2630 руб.».\n"
    "4. Если инструмент вернул error или refused, скажи об этом прямо. Если данных нет, напиши "
    "«в базе знаний не найдено». Если ERP недоступна, напиши, что данные ERP получить не удалось. "
    "Остаток 0 и отсутствие данных – разные ответы."
)

_NUMBER = r"(?<![\w-])(?:\d{1,3}(?:[ \u00a0\u202f]\d{3})+|\d+)(?![\w-])"
_WITH_UNIT = re.compile(rf"({_NUMBER})\s*(руб|₽|шт)")
_GLUED_UNIT = re.compile(r"(\d)(руб|₽|шт)")
_REPLACEMENT = re.compile(r"(\S+) -REPLACED_BY-> (\S+)")
_LETTER = "A-Za-zА-Яа-яЁё"
_CODE_LIKE = re.compile(rf"(?<![0-9{_LETTER}])[{_LETTER}]{{1,2}}[- ]?\d{{2,4}}[{_LETTER}]?(?![0-9{_LETTER}])")
_DATE = re.compile(r"\d{1,2}\.\d{1,2}\.\d{2,4}")
_COUNT = re.compile(r"(?<![\w-])\d+(?:(?=\s*шт)|(?=-?х\b)|(?![\w-]))")
_WORD_NUMBERS = {
    "один": 1,
    "одну": 1,
    "одна": 1,
    "одной": 1,
    "два": 2,
    "две": 2,
    "двух": 2,
    "пару": 2,
    "три": 3,
    "трёх": 3,
    "трех": 3,
    "четыре": 4,
    "четырёх": 4,
    "четырех": 4,
    "пять": 5,
    "пяти": 5,
    "шесть": 6,
    "шести": 6,
    "семь": 7,
    "семи": 7,
    "восемь": 8,
    "восьми": 8,
    "девять": 9,
    "девяти": 9,
    "десять": 10,
    "десяти": 10,
}


@dataclass
class _State:
    question: str
    asked_codes: set[str]
    known_codes: set[str]
    quantities: set[int]
    warehouses: set[str]
    steps: list[ToolStep] = field(default_factory=list)
    sources: list[str] = field(default_factory=list)
    cache: dict[str, dict] = field(default_factory=dict)
    replacements: dict[str, str] = field(default_factory=dict)
    resolved_codes: set[str] = field(default_factory=set)
    invoked: set[str] = field(default_factory=set)
    erp_failed: set[str] = field(default_factory=set)
    useful: int = 0
    pushes: int = 0
    no_data: int = 0
    kb_refused: int = 0
    order_id: str | None = None


def _quantities(question: str) -> set[int]:
    # Цифры внутри кодов («AR 210») и дат количеством не считаются.
    text = _CODE_LIKE.sub(lambda match: " " if normalize_code(match.group()) else match.group(), question)
    text = _DATE.sub(" ", text).lower()
    found = {int(raw) for raw in _COUNT.findall(text)}
    return found | {value for word, value in _WORD_NUMBERS.items() if re.search(rf"\b{word}\b", text)}


def _digits(raw: str) -> str:
    return re.sub(r"\D", "", raw)


def _tool_text(state: _State) -> str:
    return json.dumps([step.result for step in state.steps], ensure_ascii=False)


def _unsupported(text: str, state: _State) -> list[str]:
    wrong = [code for code in find_codes(text) if code not in state.known_codes]
    numbers = set(re.findall(r"\d+", _tool_text(state)))
    wrong += [f"{_digits(raw)} {unit}" for raw, unit in _WITH_UNIT.findall(text) if _digits(raw) not in numbers]
    return wrong


def _current(state: _State, part: str) -> str:
    seen = {part}
    while state.replacements.get(part) and state.replacements[part] not in seen:
        part = state.replacements[part]
        seen.add(part)
    return part


def _view(name: str, result: dict) -> dict:
    if name not in KNOWLEDGE_TOOLS or "error" in result:
        return result
    shown = {"answer": result.get("answer", ""), "refused": bool(result.get("refused"))}
    if result.get("facts"):
        shown["facts"] = result["facts"][:MAX_FACTS_FOR_MODEL]
    return shown


def _remember(state: _State, name: str, result: dict) -> None:
    codes = find_codes(json.dumps(result, ensure_ascii=False))
    state.known_codes.update(codes)
    for fact in result.get("facts") or []:
        match = _REPLACEMENT.search(str(fact))
        if match:
            old, new = (find_codes(part) for part in match.groups())
            if len(old) == 1 and len(new) == 1:
                state.replacements[old[0]] = new[0]
    for source in result.get("sources") or []:
        if isinstance(source, str) and source not in state.sources:
            state.sources.append(source)
    if "error" in result:
        if result.get("kind") == "not_found" or "нет данных" in str(result["error"]):
            state.no_data += 1
    elif name in KNOWLEDGE_TOOLS and result.get("refused"):
        state.no_data += 1
        state.kb_refused += 1
    else:
        state.useful += 1
        state.resolved_codes.update(codes)
        if name == ORDER_TOOL and result.get("order_id"):
            state.order_id = str(result["order_id"])


def _run_tool(tool: Callable[..., dict], arguments: dict) -> tuple[dict | None, str | None, bool]:
    failure = ""
    for _ in range(ERP_ATTEMPTS):
        try:
            result = tool(**arguments)
        except ErpUnavailable as exc:
            failure = str(exc)
            continue
        except LLMError:
            raise
        except Exception as exc:
            return None, f"инструмент завершился ошибкой: {exc}", False
        return (result if isinstance(result, dict) else {"result": result}), None, False
    return None, f"ERP недоступна после {ERP_ATTEMPTS} попыток: {failure}", True


def _reject(state: _State, name: str, arguments: dict, error: str) -> dict:
    state.steps.append(ToolStep(name, arguments, error=error))
    return {"error": error}


def _check(state: _State, name: str, arguments: dict) -> str | None:
    part = arguments.get("part_id")
    if part is not None and part not in state.known_codes:
        return (
            f"номер детали {part} не встречался ни в вопросе, ни в результатах инструментов. "
            "Сначала вызови search_knowledge и возьми номер детали из его ответа"
        )
    if part is not None and _current(state, part) != part and (name == ORDER_TOOL or part not in state.asked_codes):
        return f"деталь {part} снята с производства, актуальная деталь {_current(state, part)}. Повтори вызов с ней"
    model = arguments.get("model")
    asked_models = sorted(code for code in state.asked_codes if code_type(code) == "Model")
    if model is not None and model not in (asked_models or state.known_codes):
        named = f", в вопросе названа {', '.join(asked_models)}" if asked_models else ""
        return f"код модели {model} пользователь не называл{named}"
    warehouse = arguments.get("warehouse")
    if warehouse is not None and state.warehouses and warehouse not in state.warehouses:
        return f"склад {warehouse} пользователь не называл, в вопросе назван {', '.join(sorted(state.warehouses))}"
    if name == ORDER_TOOL and state.order_id:
        return f"заказ {state.order_id} уже создан, второй заказ в одном диалоге не создаётся"
    return None


def _handle(call: ToolCall, state: _State, tools: dict[str, Callable[..., dict]], confirm: bool) -> dict | AgentResult:
    name = call.name
    if name not in tools or name not in PARAMETERS:
        return _reject(state, name, {}, f"неизвестный инструмент {name!r}, доступны: {', '.join(PARAMETERS)}")
    if not isinstance(call.arguments, dict) or "_raw" in call.arguments:
        return _reject(state, name, {}, "аргументы не разобраны: нужен JSON-объект с параметрами инструмента")
    arguments = normalize_arguments(name, call.arguments)
    error = validate_arguments(name, arguments) or _check(state, name, arguments)
    if error:
        return _reject(state, name, arguments, error)
    key = json.dumps([name, arguments], ensure_ascii=False, sort_keys=True)
    if key in state.cache:
        return state.cache[key]
    if name == ORDER_TOOL:
        if arguments["qty"] not in state.quantities:
            if state.quantities:
                named = ", ".join(map(str, sorted(state.quantities)))
                error = f"количество {arguments['qty']} пользователь не называл, в вопросе названо: {named}"
                return _reject(state, name, arguments, error)
            _reject(state, name, arguments, "количество не названо в вопросе")
            return _result(state, f"Уточните, сколько штук детали {arguments['part_id']} нужно заказать.")
        if not confirm:
            answer = (
                f"Подготовлен заказ детали {arguments['part_id']}: количество {arguments['qty']}, "
                f"склад {arguments['warehouse']}, модель {arguments['model']}. Заказ не создан: нужно подтверждение."
            )
            pending = {"tool": name, "args": arguments}
            return AgentResult(answer, state.steps, state.sources, needs_confirmation=True, pending_action=pending)
    state.invoked.add(name)
    result, failure, erp_down = _run_tool(tools[name], arguments)
    if result is None:
        if erp_down:
            state.erp_failed.add(key)
        return _reject(state, name, arguments, failure or "инструмент не вернул результат")
    state.erp_failed.discard(key)
    state.steps.append(ToolStep(name, arguments, result=result, error=result.get("error")))
    _remember(state, name, result)
    state.cache[key] = _view(name, result)
    return state.cache[key]


def _describe(step: ToolStep) -> str | None:
    result, args = step.result or {}, step.args
    if step.error or result.get("refused"):
        return None
    if step.tool in KNOWLEDGE_TOOLS:
        return str(result.get("answer", "")).strip() or None
    if step.tool == "check_stock":
        return f"остаток {args.get('part_id')} на складе {args.get('warehouse')}: {result.get('qty')} шт."
    if step.tool == "get_price":
        return f"цена {args.get('part_id')}: {result.get('price_rub')} руб."
    return f"создан заказ {result.get('order_id')}"


def _known(state: _State) -> str:
    return " ".join(text for text in map(_describe, state.steps) if text)


def _result(state: _State, answer: str, refused: bool = False) -> AgentResult:
    return AgentResult(answer, state.steps, state.sources, refused=refused)


def _unresolved(state: _State) -> list[str]:
    return [code for code in sorted(state.asked_codes) if code not in state.resolved_codes]


def _must_refuse(state: _State) -> bool:
    # Данных нет вовсе, либо поиск отказал, а код из вопроса так и не встретился ни в одном результате.
    return (state.useful == 0 and state.no_data > 0) or (state.kb_refused > 0 and bool(_unresolved(state)))


def _unfinished(text: str, state: _State) -> str | None:
    if state.pushes >= MAX_PUSHES or state.useful == 0 or _must_refuse(state):
        return None
    if not any(code_type(code) == "Part" for code in state.known_codes):
        return None
    question = state.question.lower()
    if ORDER_ASKED.search(question):
        return None if any(step.tool == ORDER_TOOL for step in state.steps) else PUSH_ORDER
    for tool, pattern in ASKED.items():
        if tool not in state.invoked and pattern.search(question):
            return PUSH_TOOL[tool]
    return f"{PUSH_REFUSAL} {_known(state)}" if "не найдено" in text.lower() else None


def _finish(text: str, state: _State, llm: LLMClient, messages: list[dict]) -> AgentResult:
    text = _GLUED_UNIT.sub(r"\1 \2", text.strip())
    wrong = _unsupported(text, state)
    unverified = False
    if wrong:
        fix = (
            f"В ответе есть данные, которых нет ни в вопросе, ни в результатах инструментов: {', '.join(wrong)}. "
            "Исправь ответ: оставь только коды, цены и остатки из результатов инструментов."
        )
        retry = [*messages, {"role": "assistant", "content": text}, {"role": "user", "content": fix}]
        text = _GLUED_UNIT.sub(r"\1 \2", llm.chat(retry).content.strip())
        unverified = bool(_unsupported(text, state))
    said_no = "не найдено" in text.lower()
    refused = unverified or _must_refuse(state) or (said_no and state.useful == 0)
    if unverified:
        text = f"{REFUSAL} Ответ не подтверждается результатами инструментов."
    elif refused:
        extra = [c for c in find_codes(text) if code_type(c) == "Part" and c not in state.asked_codes]
        if not said_no or extra or _WITH_UNIT.search(text):
            text = REFUSAL
    else:
        # Данные получены: фраза «не найдено» про часть вопроса не должна стирать остальной ответ.
        informative = [part for part in re.split(r"(?<=[.!?])\s+", text) if "не найдено" not in part.lower()]
        if not informative:
            text = _known(state) or "Ответ получить не удалось."
        queried = [step.args.get("part_id") for step in state.steps if step.error is None and "part_id" in step.args]
        named = find_codes(text)
        unnamed = [part for part in dict.fromkeys(queried) if part not in state.asked_codes and part not in named]
        if unnamed:
            text = f"Деталь {', '.join(unnamed)}. {text}"
    if state.erp_failed and not ("erp" in text.lower() and "не удалось" in text.lower()):
        text = f"{text} {ERP_FAILED}"
    if state.order_id and state.order_id not in text:
        text = f"{text} Номер заказа: {state.order_id}."
    return _result(state, text, refused=refused)


def run_agent(
    question: str,
    llm: LLMClient,
    tools: dict[str, Callable[..., dict]],
    *,
    max_steps: int = 6,
    confirm: bool = False,
) -> AgentResult:
    """Ведёт диалог с моделью в цикле «рассуждение, вызов инструмента, наблюдение».

    Модель получает `TOOL_SCHEMAS` через `llm.chat(..., tools=...)`. Каждый вызов записывается
    в `steps` как `ToolStep`. Агент сам проверяет номер детали в аргументах (он должен встречаться
    в вопросе или в результатах прошлых инструментов), количество в заказе (должно быть названо
    пользователем) и повторные вызовы. При `ErpUnavailable` вызов повторяется до двух раз.
    Заказ создаётся только при `confirm=True`, иначе агент возвращает `needs_confirmation=True`
    и `pending_action`. Перед выдачей ответа коды, цены и остатки сверяются с вопросом
    и результатами инструментов.
    """
    asked = set(find_codes(question))
    state = _State(question, asked, set(asked), _quantities(question), named_warehouses(question))
    messages: list[dict] = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}]
    nudged = False
    for _ in range(max_steps + EXTRA_TURNS):
        reply = llm.chat(messages, tools=TOOL_SCHEMAS)
        if not reply.tool_calls:
            push = _unfinished(reply.content, state)
            if push:
                state.pushes += 1
                messages += [reply.as_message(), {"role": "user", "content": push}]
                continue
            if state.steps:
                return _finish(reply.content, state, llm, messages)
            if nudged:
                return _result(state, REFUSAL, refused=True)
            nudged = True
            messages += [reply.as_message(), {"role": "user", "content": NUDGE}]
            continue
        if len(state.steps) >= max_steps:
            break
        messages.append(reply.as_message())
        for call in reply.tool_calls:
            if len(state.steps) >= max_steps:
                outcome: dict | AgentResult = {"error": "лимит шагов исчерпан, вызов не выполнен"}
            else:
                outcome = _handle(call, state, tools, confirm)
            if isinstance(outcome, AgentResult):
                return outcome
            messages.append(tool_message(call, outcome))
    if _must_refuse(state):
        return _result(state, REFUSAL, refused=True)
    known = _known(state)
    answer = f"{INTERRUPTED} Что удалось узнать: {known}" if known else f"{INTERRUPTED} Данных получить не удалось."
    if state.erp_failed:
        answer = f"{answer} {ERP_FAILED}"
    if state.order_id and state.order_id not in answer:
        answer = f"{answer} Номер заказа: {state.order_id}."
    return _result(state, answer)
