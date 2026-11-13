"""Клиент языковой модели с интерфейсом, не привязанным к поставщику.

Генерация, эмбеддинги и реранкер говорят на OpenAI-совместимом HTTP,
но ходят на свои адреса:

- POST {LLM_BASE_URL}/chat/completions
- POST {EMBEDDING_BASE_URL}/embeddings
- POST {RERANKER_BASE_URL}/rerank

Имя модели и ключ тоже задаются окружением. Бизнес-логика вызывает только этот класс.
"""

from __future__ import annotations

import time
from typing import Any

import httpx

from config import Settings
from errors import ConfigurationError, LLMError

_RETRYABLE_STATUS = {408, 409, 429, 500, 502, 503, 504}


class LLMClient:
    """Тонкая обёртка над HTTP API. Сокет открывается только в момент запроса."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._client: httpx.Client | None = None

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
        delay_seconds = 0.5
        last_status: int | None = None

        # Регламент просит ограниченный повтор при 429, таймауте и 5xx.
        # Тело ответа и заголовок авторизации в журнал не пишутся.
        for attempt in range(1, 4):
            try:
                response = self._http().post(url, headers=headers, json=payload)
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                if attempt == 3:
                    raise LLMError("Таймаут или сетевая ошибка при обращении к модели") from exc
                time.sleep(delay_seconds)
                delay_seconds *= 2
                continue

            if response.status_code in _RETRYABLE_STATUS and attempt < 3:
                last_status = response.status_code
                time.sleep(delay_seconds)
                delay_seconds *= 2
                continue
            if response.status_code >= 400:
                raise LLMError(f"Модель вернула HTTP {response.status_code}")
            try:
                body = response.json()
            except ValueError as exc:
                raise LLMError("Модель вернула не JSON") from exc
            if not isinstance(body, dict):
                raise LLMError("Модель вернула неожиданный JSON")
            return body

        raise LLMError(f"Модель недоступна, последний статус {last_status}")

    def _http(self) -> httpx.Client:
        if self._client is None:
            # Локальная Ollama живёт на 127.0.0.1. Системный прокси Windows
            # отдаёт на этот адрес пустой 503, поэтому окружение прокси не читается.
            self._client = httpx.Client(
                timeout=self._settings.request_timeout_seconds,
                trust_env=False,
            )
        return self._client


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
