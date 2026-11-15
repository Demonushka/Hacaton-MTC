"""Клиент языковой модели с интерфейсом, не привязанным к поставщику.

Генерация, эмбеддинги и реранкер говорят на OpenAI-совместимом HTTP,
но ходят на свои адреса:

- POST {LLM_BASE_URL}/chat/completions
- POST {EMBEDDING_BASE_URL}/embeddings
- POST {RERANKER_BASE_URL}/rerank

Имя модели и ключ тоже задаются окружением. Бизнес-логика вызывает только этот класс.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Any

import httpx

from config import Settings
from errors import ConfigurationError, LLMError

logger = logging.getLogger(__name__)

# Лимит платформы — 1200 с на весь запуск. Обращения к модели
# останавливаются раньше, чтобы submission.csv успел записаться.
PLATFORM_LIMIT_SECONDS = 1200.0
RUN_BUDGET_SECONDS = 1050.0
# Таймаут запроса — 60 с, повтор только один. Бюджет вопроса покрывает
# обе попытки и паузу перед повтором, но не вторую повторную попытку.
QUESTION_BUDGET_SECONDS = 200.0

# 408 и 5xx часто проходят со второй попытки. 409, 400 и ошибки доступа
# повторять бессмысленно: тот же запрос завершится так же.
_RETRYABLE_STATUS = {408, 429, 500, 502, 503, 504}
# Одна повторная попытка: исходный запрос и ещё один. Третью не делаем.
_MAX_ATTEMPTS = 2
_TIMEOUT_ATTEMPTS = 2
_BACKOFF_START = 0.5
# Быстрые повторы 429 в журнале прогона заканчивались тем же отказом.
# Единственная повторная попытка ждёт 5 с, чтобы лимит успел восстановиться.
_RATE_LIMIT_WAITS = (5.0, 15.0)
_RETRY_AFTER_CAP = 20.0
_MIN_ATTEMPT_SECONDS = 5.0
_DEADLINE_MARGIN = 2.0


class LLMClient:
    """Тонкая обёртка над HTTP API. Сокет открывается только в момент запроса."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._client: httpx.Client | None = None
        self._client_lock = threading.Lock()
        self._run_deadline: float | None = None
        # Предел вопроса нельзя держать в общем поле: несколько вопросов
        # идут в разных потоках и затирали бы чужой дедлайн.
        self._question_local = threading.local()

    def set_run_deadline(self, deadline: float | None) -> None:
        """Монотонный предел всех обращений этого клиента. None снимает предел."""
        self._run_deadline = deadline

    def begin_question(self, budget_seconds: float) -> None:
        """Ограничить вопрос текущего потока, не трогая общий предел запуска."""
        self._question_local.deadline = time.monotonic() + max(0.0, budget_seconds)

    def end_question(self) -> None:
        """Снять предел вопроса в этом потоке, чтобы следующий начал свой отсчёт."""
        self._question_local.deadline = None

    def close(self) -> None:
        if self._client is not None:
            self._client.close()
            self._client = None

    def complete(self, messages: list[dict[str, str]]) -> str:
        """Получить текст ответа модели. Пустой ответ считается ошибкой."""
        self._require(
            self._settings.llm_base_url,
            self._settings.llm_model,
            self._settings.llm_api_key,
            "генерации",
        )
        payload = build_chat_payload(
            model=self._settings.llm_model,
            messages=messages,
            temperature=self._settings.temperature,
            max_tokens=self._settings.max_tokens,
        )
        body = self._post(
            self._settings.llm_base_url,
            "/chat/completions",
            payload,
            self._settings.llm_api_key,
        )
        answer = parse_message_content(body)
        if not answer:
            raise LLMError("Модель вернула пустой ответ")
        return answer

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Посчитать плотные векторы. Пустой вход не вызывает сеть."""
        if not texts:
            return []
        key = self._settings.embedder_api_key or self._settings.llm_api_key
        self._require(
            self._settings.embedding_base_url,
            self._settings.embedding_model,
            key,
            "эмбеддингов",
        )
        body = self._post(
            self._settings.embedding_base_url,
            "/embeddings",
            {"model": self._settings.embedding_model, "input": texts},
            key,
        )
        return parse_embeddings(body, expected=len(texts))

    def rerank(self, query: str, documents: list[str], top_n: int) -> list[int]:
        """Вернуть индексы документов в порядке реранкера.

        Вызов необязателен для решения. Если модель реранкера не задана,
        метод сообщает об этом и не подставляет имя модели сам.
        Адрес берётся из настроек реранкера, а не из адреса генерации.
        """
        if not documents:
            return []
        key = self._settings.reranker_api_key or self._settings.llm_api_key
        self._require(
            self._settings.reranker_base_url,
            self._settings.reranker_model,
            key,
            "реранжирования",
        )
        body = self._post(
            self._settings.reranker_base_url,
            "/rerank",
            {
                "model": self._settings.reranker_model,
                "query": query,
                "documents": documents,
                "top_n": max(1, min(top_n, len(documents))),
            },
            key,
        )
        return parse_rerank_indices(body)

    def _require(self, base_url: str, model: str, api_key: str, purpose: str) -> None:
        if not base_url:
            raise ConfigurationError(f"Не задан адрес API для {purpose}")
        if not model:
            raise ConfigurationError(f"Не задана модель для {purpose}")
        if not api_key:
            raise ConfigurationError(f"Не задан ключ API для {purpose}")

    def _post(self, base_url: str, path: str, payload: dict[str, Any], api_key: str) -> dict[str, Any]:
        url = f"{base_url.rstrip('/')}{path}"
        headers = {"Authorization": f"Bearer {api_key}"}
        backoff = _BACKOFF_START
        rate_limit_index = 0
        last_status: int | None = None
        call_limit = _MAX_ATTEMPTS

        # Тело ответа, адрес с ключом и заголовок авторизации в журнал не пишутся.
        for attempt in range(1, _MAX_ATTEMPTS + 1):
            timeout = self._attempt_timeout(path)
            started = time.perf_counter()
            try:
                response = self._http().post(
                    url,
                    headers=headers,
                    json=payload,
                    timeout=timeout,
                )
            except httpx.TimeoutException as exc:
                call_limit = _TIMEOUT_ATTEMPTS
                self._log_attempt(path, attempt, call_limit, time.perf_counter() - started, "таймаут")
                if attempt >= _TIMEOUT_ATTEMPTS or not self._pause(path, backoff):
                    raise LLMError("Таймаут или сетевая ошибка при обращении к модели") from exc
                backoff *= 2
                continue
            except httpx.TransportError as exc:
                self._log_attempt(path, attempt, _MAX_ATTEMPTS, time.perf_counter() - started, "сеть")
                if attempt >= _MAX_ATTEMPTS or not self._pause(path, backoff):
                    raise LLMError("Таймаут или сетевая ошибка при обращении к модели") from exc
                backoff *= 2
                continue

            status = response.status_code
            self._log_attempt(path, attempt, call_limit, time.perf_counter() - started, str(status))
            if status in _RETRYABLE_STATUS and attempt < _MAX_ATTEMPTS:
                last_status = status
                delay = self._retry_delay(status, response, backoff, rate_limit_index)
                if status == 429:
                    rate_limit_index += 1
                else:
                    backoff *= 2
                if not self._pause(path, delay):
                    raise LLMError(f"Модель вернула HTTP {status}")
                continue
            if status >= 400:
                raise LLMError(f"Модель вернула HTTP {status}")
            try:
                body = response.json()
            except ValueError as exc:
                raise LLMError("Модель вернула не JSON") from exc
            if not isinstance(body, dict):
                raise LLMError("Модель вернула неожиданный JSON")
            return body

        raise LLMError(f"Модель недоступна, последний статус {last_status}")

    def _attempt_timeout(self, path: str) -> float:
        """Не начинать запрос, который заведомо выйдет за оставшийся запас."""
        configured = float(self._settings.request_timeout_seconds)
        remaining = self._remaining()
        if remaining is None:
            return configured
        available = remaining - _DEADLINE_MARGIN
        if available < _MIN_ATTEMPT_SECONDS:
            logger.info(
                "Обращение %s не начато: до лимита %.1f с",
                path,
                max(0.0, remaining),
            )
            raise LLMError("Лимит времени выполнения исчерпан до обращения к модели")
        return min(configured, available)

    def _remaining(self) -> float | None:
        marks = [
            mark
            for mark in (self._run_deadline, getattr(self._question_local, "deadline", None))
            if mark is not None
        ]
        if not marks:
            return None
        return min(marks) - time.monotonic()

    def _retry_delay(
        self,
        status: int,
        response: httpx.Response,
        backoff: float,
        rate_limit_index: int,
    ) -> float:
        if status != 429:
            return backoff
        scheduled = _RATE_LIMIT_WAITS[min(rate_limit_index, len(_RATE_LIMIT_WAITS) - 1)]
        hinted = _retry_after_seconds(response)
        if hinted is None:
            return scheduled
        # Заголовок не должен ни сокращать нашу паузу, ни удерживать запуск надолго.
        return max(scheduled, min(hinted, _RETRY_AFTER_CAP))

    def _pause(self, path: str, delay: float) -> bool:
        """Подождать перед повтором. False значит, что пауза уже не входит в лимит."""
        remaining = self._remaining()
        if remaining is not None and delay + _MIN_ATTEMPT_SECONDS > remaining:
            logger.info(
                "Повтор %s отменён: до лимита %.1f с, пауза %.1f с не помещается",
                path,
                max(0.0, remaining),
                delay,
            )
            return False
        logger.info("Пауза %.1f с перед повтором %s", delay, path)
        time.sleep(delay)
        return True

    def _log_attempt(self, path: str, attempt: int, limit: int, elapsed: float, status: str) -> None:
        logger.info(
            "Обращение %s, попытка %s из %s, %.3f с, статус %s",
            path,
            attempt,
            limit,
            elapsed,
            status,
        )

    def _http(self) -> httpx.Client:
        client = self._client
        if client is not None:
            return client
        with self._client_lock:
            if self._client is None:
                # Локальная Ollama живёт на 127.0.0.1. Системный прокси Windows
                # отдаёт на этот адрес пустой 503, поэтому окружение прокси не читается.
                self._client = httpx.Client(
                    timeout=self._settings.request_timeout_seconds,
                    trust_env=False,
                )
            return self._client


def _retry_after_seconds(response: httpx.Response) -> float | None:
    """Прочитать Retry-After в секундах. Дату и пустое значение не угадывать."""
    raw = response.headers.get("Retry-After", "").strip()
    if not raw:
        return None
    try:
        value = float(raw)
    except ValueError:
        return None
    if value <= 0:
        return None
    return value


def build_chat_payload(
    *,
    model: str,
    messages: list[dict[str, str]],
    temperature: float,
    max_tokens: int,
) -> dict[str, Any]:
    """Тело POST /chat/completions без полей конкретного поставщика."""
    return {
        "model": model,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "messages": messages,
    }


def parse_message_content(payload: dict[str, Any]) -> str:
    """Достать текст из ответа chat/completions.

    Некоторые модели отдают content списком частей, а не строкой.
    Канал рассуждений здесь намеренно не используется: для консультанта
    нужен только итоговый текст. Если его нет, вызывающий код получит пустую строку.
    """
    try:
        message = payload["choices"][0]["message"]
    except (KeyError, IndexError, TypeError) as exc:
        raise LLMError("В ответе модели нет choices[0].message") from exc
    if not isinstance(message, dict):
        raise LLMError("Поле message имеет неожиданный тип")

    content = message.get("content")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") in {None, "text"}:
                parts.append(str(item.get("text", "")))
        return "\n".join(part.strip() for part in parts if part and part.strip()).strip()
    return ""


def parse_embeddings(payload: dict[str, Any], *, expected: int) -> list[list[float]]:
    """Разобрать ответ /embeddings и вернуть векторы в исходном порядке."""
    data = payload.get("data")
    if not isinstance(data, list):
        raise LLMError("В ответе эмбеддингов нет списка data")

    vectors: list[list[float] | None] = [None] * expected
    for fallback_index, item in enumerate(data):
        if not isinstance(item, dict) or "embedding" not in item:
            raise LLMError("Элемент эмбеддинга не содержит вектор")
        position = int(item.get("index", fallback_index))
        if position < 0 or position >= expected:
            raise LLMError("Индекс эмбеддинга выходит за пределы запроса")
        raw_vector = item["embedding"]
        if not isinstance(raw_vector, list) or not raw_vector:
            raise LLMError("Пустой вектор эмбеддинга")
        vectors[position] = [float(value) for value in raw_vector]

    if any(vector is None for vector in vectors):
        raise LLMError("Сервис эмбеддингов вернул не все векторы")
    return [vector for vector in vectors if vector is not None]


def parse_rerank_indices(payload: dict[str, Any]) -> list[int]:
    """Достать индексы из ответа /rerank.

    Учебный пример допускает ключ results или data. Живая схема платформы
    ещё не подтверждалась, поэтому другие формы считаются ошибкой, а не успехом.
    """
    entries = payload.get("results", payload.get("data"))
    if not isinstance(entries, list):
        raise LLMError("Неизвестный формат ответа реранкера")
    indices: list[int] = []
    for item in entries:
        if not isinstance(item, dict) or "index" not in item:
            raise LLMError("Элемент реранкера не содержит index")
        indices.append(int(item["index"]))
    return indices
