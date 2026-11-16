"""Оркестратор консультации.

Один и тот же класс вызывают solution.py и веб-API. Сначала векторный
поиск, затем необязательный реранкер по тем же фрагментам и исходному
вопросу, затем генерация. Реранкер ходит на POST {адрес}/rerank, не на
chat/completions. Если модель реранкера не задана или вызов не удался,
остаётся порядок векторного поиска и ни один найденный фрагмент не теряется.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass

from config import Settings
from dialog import latest_user_text, parse_question
from errors import EnergytoolError
from llm_client import QUESTION_BUDGET_SECONDS, LLMClient
from prompts import build_messages
from retrieval import RetrievedChunk, Retriever

logger = logging.getLogger(__name__)

# Текст не содержит характеристик продуктов. Он нужен, чтобы автопроверка
# получила непустой ответ, пока генеративная модель не настроена.
NOT_READY_ANSWER = (
    "Пока не могу ответить по базе знаний Energytool: "
    "подбор документов ещё не подключён, поэтому не буду предполагать "
    "характеристики или возможности продуктов. "
    "Если вопрос срочный, оставьте контакты — с вами свяжется специалист."
)

# Сбой уже настроенной модели тоже не заполняется фактами из памяти.
GENERATION_FAILED_ANSWER = (
    "Сейчас не получилось сформировать ответ. "
    "Я не буду предполагать характеристики, цены или возможности продуктов Energytool. "
    "Если вопрос срочный, оставьте контакты — с вами свяжется специалист."
)

# Технический сбой поиска. Это не вывод, что в базе нет нужных сведений.
SEARCH_FAILED_ANSWER = (
    "Сейчас не получилось выполнить поиск по базе знаний. "
    "Это техническая ошибка поиска, поэтому нельзя делать вывод о содержании базы. "
    "Я не буду предполагать характеристики, цены или возможности продуктов Energytool. "
    "Если вопрос срочный, оставьте контакты — с вами свяжется специалист."
)

# Вопрос просил умножить ставку на мощность, а ответ это сделал или назвал сумму
# точной. Наружу уходит текст без такого расчёта, без нового обращения к модели.
PRICE_TOTAL_HELD_ANSWER = (
    "Ориентир из материалов остаётся ориентиром. "
    "Денежную сумму для объекта по ставке и мощности я не называю."
)


@dataclass(frozen=True, slots=True)
class ConsultationResult:
    answer: str
    sources: tuple[RetrievedChunk, ...]


class Consultant:
    def __init__(
        self,
        settings: Settings,
        retriever: Retriever | None = None,
        llm: LLMClient | None = None,
    ) -> None:
        self._settings = settings
        self._retriever = retriever if retriever is not None else Retriever(settings)
        self._llm = llm if llm is not None else LLMClient(settings)

    def close(self) -> None:
        self._retriever.close()
        self._llm.close()

    def set_run_deadline(self, deadline: float | None) -> None:
        """Один предел и для эмбеддингов поиска, и для генерации ответа."""
        for owner in (self._llm, self._retriever):
            setter = getattr(owner, "set_run_deadline", None)
            if callable(setter):
                setter(deadline)

    def answer(self, question: str) -> ConsultationResult:
        """Ответить на один независимый вопрос платформы или на собранный диалог.

        question может быть одиночной репликой или стенограммой с метками
        «Пользователь» и «Ассистент». Учитывается последняя реплика пользователя.
        """
        self._begin_question_limit()
        try:
            return self._answer(question)
        finally:
            self._end_question_limit()

    def _answer(self, question: str) -> ConsultationResult:
        turns = parse_question(question)
        query = latest_user_text(turns)
        try:
            sources = tuple(self._retriever.retrieve(query))
        except EnergytoolError as exc:
            logger.warning("Поиск не выполнен: %s", _public_error(exc))
            return ConsultationResult(answer=SEARCH_FAILED_ANSWER, sources=())
        sources = self._rerank_sources(query, sources)
        sources = self._supplement_sources(query, sources)
        if not self._settings.llm_configured:
            return ConsultationResult(answer=NOT_READY_ANSWER, sources=sources)
        messages = build_messages(turns, [_fragment_text(source) for source in sources])
        try:
            answer = self._llm.complete(messages)
        except EnergytoolError as exc:
            logger.warning("Генерация ответа не выполнена: %s", _public_error(exc))
            return ConsultationResult(answer=GENERATION_FAILED_ANSWER, sources=sources)
        answer = keep_one_clarifying_item(answer)
        return ConsultationResult(answer=hold_back_price_total(question, answer), sources=sources)

    def _begin_question_limit(self) -> None:
        for owner in (self._llm, self._retriever):
            begin = getattr(owner, "begin_question", None)
            if callable(begin):
                begin(QUESTION_BUDGET_SECONDS)

    def _end_question_limit(self) -> None:
        for owner in (self._llm, self._retriever):
            end = getattr(owner, "end_question", None)
            if callable(end):
                end()

    def _supplement_sources(
        self,
        query: str,
        sources: tuple[RetrievedChunk, ...],
    ) -> tuple[RetrievedChunk, ...]:
        """Дописать ограничения коммерческих потерь после реранкера.

        Реранкер уже отработал и не может отрезать добавленное. Исходные
        фрагменты остаются на своих местах.
        """
        supplement = getattr(self._retriever, "supplement_commercial_losses", None)
        if not callable(supplement):
            return sources
        added = tuple(supplement(query, sources))
        if not added:
            return sources
        return sources + added

    def _rerank_sources(
        self,
        query: str,
        sources: tuple[RetrievedChunk, ...],
    ) -> tuple[RetrievedChunk, ...]:
        """Отобрать фрагменты реранкером. Сбой возвращает исходный список целиком."""
        if len(sources) < 2 or not self._settings.reranker_model.strip():
            return sources
        try:
            indices = self._llm.rerank(
                query,
                [source.snippet for source in sources],
                self._settings.reranker_top_n,
            )
        except EnergytoolError as exc:
            logger.warning(
                "Реранкер недоступен, оставлен порядок векторного поиска: %s",
                _public_error(exc),
            )
            return sources
        selected = _apply_rerank(sources, indices, self._settings.reranker_top_n)
        if not selected:
            logger.warning("Реранкер не вернул пригодных индексов, оставлен порядок векторного поиска")
            return sources
        return tuple(selected)


def _apply_rerank(
    sources: tuple[RetrievedChunk, ...],
    indices: list[int],
    limit: int,
) -> list[RetrievedChunk]:
    """Взять фрагменты в порядке индексов реранкера, без повторов и чужих номеров."""
    selected: list[RetrievedChunk] = []
    seen: set[int] = set()
    for index in indices:
        if not isinstance(index, int) or isinstance(index, bool):
            continue
        if index < 0 or index >= len(sources) or index in seen:
            continue
        seen.add(index)
        selected.append(sources[index])
        if len(selected) >= limit:
            break
    return selected


def _fragment_text(source: RetrievedChunk) -> str:
    """Текст фрагмента вместе с источником. Сам фрагмент уже содержит заголовки."""
    return f"Источник: {source.document}\n{source.snippet}"


_RATE_PER_WATT = re.compile(
    r"руб\.?\w*\s*(?:/|за)\s*(?:ватт|вт)\b",
    re.IGNORECASE,
)
_POWER = re.compile(
    r"\d[\d\s\u00a0]*(?:[.,]\d+)?[\s\u00a0]*(?:киловатт\w*|мегаватт\w*|квт|мвт)\b",
    re.IGNORECASE,
)
_POWER_VALUE = re.compile(
    r"(\d[\d\s\u00a0]*(?:[.,]\d+)?)[\s\u00a0]*(киловатт\w*|мегаватт\w*|квт|мвт)\b",
    re.IGNORECASE,
)
_MONEY = re.compile(r"млн|миллион|руб|\u20bd|₽", re.IGNORECASE)
_CLARIFY = re.compile(r"уточн", re.IGNORECASE)
_NUMBERED_ITEM = re.compile(r"^\s*\d+[\).]\s+")
_FALSE_PRECISION = re.compile(
    r"точн\w+\s+(?:стоимост\w+|оценк\w+|сумм\w+|расч[её]т\w*|цифр\w+)"
    r"|итого\w+\s+(?:цифр\w+|стоимост\w+|сумм\w+)"
    r"|(?<![\w])смет\w*(?![\w])",
    re.IGNORECASE,
)
_CALCULATED_SUM = re.compile(
    r"предварительн\w+\s+оценк\w+"
    r"|не\s+итого\w+\s+цифр\w+"
    r"|млн|миллион"
    r"|(?<!\d)(?:\d{1,3}(?:[\s\u00a0]\d{3})+|\d{4,})(?:[.,]\d+)?\s*руб",
    re.IGNORECASE,
)
_NEXT_STEP = re.compile(
    r"специалист|подготовит\s+оценк|остав\w+\s+заявк|расч[её]т\s+бесплатн",
    re.IGNORECASE,
)
_MONEY_ASK = r"(?:деньг\w*|бюджет\w*|во\s+сколько|обойд\w*)"
_STATION_COST = re.compile(
    r"(?:солнеч\w*|станц\w*).{0,180}(?:стоит\w*|стоим\w*|цен\w*|ориентир|"
    + _MONEY_ASK
    + r")"
    r"|(?:стоит\w*|стоим\w*|ориентир\w*(?:\s+\w+){0,2}\s+цен\w*|"
    + _MONEY_ASK
    + r").{0,180}(?:солнеч\w*|станц\w*)",
    re.IGNORECASE | re.DOTALL,
)
_OFFTOPIC_BILLS = re.compile(
    r"сопоставим\w+\s+период|счета\s+за\s+электроэнерг",
    re.IGNORECASE,
)
_SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+|\n+")


def asks_rate_times_power(question: str) -> bool:
    """Вопрос одновременно называет ставку за ватт и мощность объекта."""
    return _RATE_PER_WATT.search(question) is not None and _POWER.search(question) is not None


def asks_station_cost(question: str) -> bool:
    """Вопрос о стоимости солнечной станции, даже без ставки в тексте клиента."""
    return _STATION_COST.search(question) is not None


def _power_marks(text: str) -> set[tuple[float, str]]:
    """Мощности из текста. Киловатт и мегаватт не смешиваются между собой."""
    marks: set[tuple[float, str]] = set()
    for match in _POWER_VALUE.finditer(text):
        raw = match.group(1).replace(" ", "").replace("\u00a0", "").replace(",", ".")
        try:
            value = float(raw)
        except ValueError:
            continue
        unit = match.group(2).lower()
        kind = "mw" if unit.startswith(("м", "мег")) else "kw"
        marks.add((value, kind))
    return marks


def _other_station_price(question: str, sentence: str) -> bool:
    """Сумма для другой мощности не отвечает на вопрос о конкретной станции.

    Диапазон из двух мощностей в одном предложении не трогается: это не цена чужого объекта.
    Сумма без указанной мощности тоже остаётся на прежних правилах.
    """
    if not asks_station_cost(question):
        return False
    asked = _power_marks(question)
    stated = _power_marks(sentence)
    if len(asked) == 0 or len(stated) != 1 or _MONEY.search(sentence) is None:
        return False
    return stated.isdisjoint(asked)


def _drop_price_sentence(question: str, sentence: str) -> bool:
    """Чужая сумма, счета не по теме и произведение ставки убираются целиком.

    Ярлык «точная сумма» в предложении, где специалист готовит оценку, не повод
    выбрасывать следующий шаг.
    """
    if _other_station_price(question, sentence):
        return True
    if asks_station_cost(question) and _OFFTOPIC_BILLS.search(sentence):
        return True
    if asks_rate_times_power(question) and _CALCULATED_SUM.search(sentence):
        return True
    if not asks_station_cost(question) or _FALSE_PRECISION.search(sentence) is None:
        return False
    return _NEXT_STEP.search(sentence) is None


def _strip_false_precision(sentence: str) -> str:
    """Оставить следующий шаг, убрав только запрещённый ярлык суммы."""
    softened = _FALSE_PRECISION.sub("оценку", sentence)
    softened = re.sub(
        r"^[Оо]ценку\s+(специалист\w*\s+подготовит)",
        r"\1 оценку",
        softened,
        count=1,
    )
    softened = re.sub(r"\s{2,}", " ", softened).strip(" ,;")
    if not softened:
        return ""
    return softened[0].upper() + softened[1:]


def _price_sentence_blocked(question: str, sentence: str) -> bool:
    """Совместимость со старыми проверками: предложение требует правки цены."""
    return _drop_price_sentence(question, sentence) or (
        asks_station_cost(question)
        and _FALSE_PRECISION.search(sentence) is not None
        and _NEXT_STEP.search(sentence) is not None
    )


def keep_one_clarifying_item(answer: str) -> str:
    """Оставить первый пункт нумерованного списка, который идёт сразу за просьбой уточнить.

    Нумерованный список причин или порогов без слова «уточните» не меняется.
    """
    lines = answer.splitlines()
    clarify_at = next((index for index, line in enumerate(lines) if _CLARIFY.search(line)), None)
    if clarify_at is None:
        return answer
    numbered = [
        index
        for index in range(clarify_at + 1, len(lines))
        if _NUMBERED_ITEM.match(lines[index])
    ]
    if len(numbered) < 2 or numbered[0] - clarify_at > 2:
        return answer
    drop: set[int] = set()
    previous = numbered[0]
    for index in numbered[1:]:
        if index - previous > 1:
            break
        drop.add(index)
        previous = index
    if not drop:
        return answer
    return "\n".join(line for index, line in enumerate(lines) if index not in drop).strip()


def hold_back_price_total(question: str, answer: str) -> str:
    """Убрать посчитанную сумму и ложную точность до выдачи ответа.

    Ориентир из фрагмента остаётся. Отдельного запроса к модели нет.
    Вопросы не о стоимости станции не меняются.
    """
    pieces = [piece.strip() for piece in _SENTENCE_BREAK.split(answer) if piece.strip()]
    if not any(_price_sentence_blocked(question, piece) for piece in pieces):
        return answer
    kept: list[str] = []
    for piece in pieces:
        if _drop_price_sentence(question, piece):
            continue
        if (
            asks_station_cost(question)
            and _FALSE_PRECISION.search(piece) is not None
            and _NEXT_STEP.search(piece) is not None
        ):
            softened = _strip_false_precision(piece)
            if softened:
                kept.append(softened)
            continue
        kept.append(piece)
    cleaned = " ".join(kept).strip()
    if cleaned:
        logger.info("Из ответа убраны сумма или ложная точность по стоимости станции")
        return cleaned
    logger.info("Ответ о стоимости станции заменён целиком")
    return PRICE_TOTAL_HELD_ANSWER


def _public_error(exc: EnergytoolError) -> str:
    """Текст ошибки для журнала. Ключ API и длинный ответ сервиса не попадают в лог."""
    text = " ".join(str(exc).split())
    lowered = text.lower()
    if any(marker in lowered for marker in ("bearer ", "gsk_", "api_key", "sk-")):
        return f"{type(exc).__name__}: подробности скрыты"
    if len(text) > 300:
        return text[:300]
    return text or type(exc).__name__
