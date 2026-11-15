"""Векторное хранилище.

Локальная разработка использует Qdrant по HTTP. Пакет qdrant-client
в списке платформы нет, поэтому клиент говорит с REST API через httpx.
Автопроверка Qdrant не поднимает: режим submission держит индекс в процессе
и сохраняет его в DATA_DIR, чтобы повторный запуск не считал векторы заново.

Формат ответа Qdrant, который этот модуль понимает, — тот, что описан
для одного безымянного вектора в Qdrant 1.20: result-список у поиска
и result.count у подсчёта. Другая форма не считается успехом.
"""

from __future__ import annotations

import json
import logging
import math
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import quote

import httpx

from config import Settings
from errors import ConfigurationError, VectorStoreError

logger = logging.getLogger(__name__)

_LOCAL_VERSION = 1


@dataclass(frozen=True, slots=True)
class IndexPoint:
    """Фрагмент, который нужно положить в индекс."""

    id: str
    vector: list[float]
    document: str
    text: str
    category: str
    title: str
    headings: str
    content_hash: str
    embedding_model: str
    chunk_index: int


@dataclass(frozen=True, slots=True)
class VectorHit:
    document: str
    snippet: str
    score: float
    category: str = ""
    title: str = ""
    headings: str = ""
    point_id: str = ""


@dataclass(frozen=True, slots=True)
class StoredChunk:
    """Текст фрагмента без вектора. Его достаточно для локального BM25."""

    id: str
    document: str
    text: str
    category: str = ""
    title: str = ""
    headings: str = ""


class VectorStore(Protocol):
    """Операции индекса. Поиск идёт по уже посчитанному вектору."""

    def search(self, vector: list[float], limit: int) -> list[VectorHit]:
        """Вернуть не больше limit совпадений, лучшие первыми."""

    def count(self) -> int:
        """Сколько фрагментов сейчас лежит в индексе."""

    def vector_size(self) -> int | None:
        """Размерность коллекции. None, если коллекции ещё нет."""

    def fingerprints(self) -> dict[str, tuple[str, str]]:
        """id -> (хеш текста, имя модели). Нужно, чтобы не считать векторы заново."""

    def ensure(self, dimension: int) -> None:
        """Создать коллекцию этой размерности, если её нет."""

    def reset(self, dimension: int) -> None:
        """Удалить коллекцию и создать пустую с новой размерностью."""

    def upsert(self, points: list[IndexPoint]) -> None:
        """Записать фрагменты. Тот же id заменяет старую запись."""

    def delete_except(self, keep_ids: set[str]) -> None:
        """Удалить фрагменты, которых больше нет в новом индексе."""

    def titles(self) -> dict[str, str]:
        """Путь документа -> заголовок. Нужен, чтобы раскрыть аббревиатуру запроса."""

    def iter_texts(self) -> list[StoredChunk]:
        """Тексты уже сохранённых фрагментов. Векторы и эмбеддинги не читаются."""


class LocalVectorStore:
    """Индекс в памяти. Файл в DATA_DIR необязателен и нужен между запусками."""

    def __init__(self, path: Path | None = None) -> None:
        self._path = path
        self._points: dict[str, IndexPoint] = {}
        self._dimension: int | None = None
        if path is not None and path.is_file():
            self._load(path)

    def search(self, vector: list[float], limit: int) -> list[VectorHit]:
        if limit <= 0 or not vector or not self._points:
            return []
        ranked = sorted(
            (
                (_cosine(vector, point.vector), point)
                for point in self._points.values()
                if len(point.vector) == len(vector)
            ),
            key=lambda item: item[0],
            reverse=True,
        )
        return [_hit(point, score) for score, point in ranked[:limit]]

    def count(self) -> int:
        return len(self._points)

    def vector_size(self) -> int | None:
        return self._dimension

    def fingerprints(self) -> dict[str, tuple[str, str]]:
        return {
            point.id: (point.content_hash, point.embedding_model)
            for point in self._points.values()
        }

    def ensure(self, dimension: int) -> None:
        if self._dimension not in (None, dimension):
            raise VectorStoreError(
                f"Локальный индекс имеет размерность {self._dimension}, а не {dimension}"
            )
        self._dimension = dimension

    def reset(self, dimension: int) -> None:
        self._points.clear()
        self._dimension = dimension
        self._save()

    def upsert(self, points: list[IndexPoint]) -> None:
        for point in points:
            if self._dimension is None:
                self._dimension = len(point.vector)
            if len(point.vector) != self._dimension:
                raise VectorStoreError("Размерность вектора не совпадает с локальным индексом")
            self._points[point.id] = point
        self._save()

    def delete_except(self, keep_ids: set[str]) -> None:
        stale = [point_id for point_id in self._points if point_id not in keep_ids]
        for point_id in stale:
            del self._points[point_id]
        if not self._points:
            self._dimension = None
        self._save()

    def titles(self) -> dict[str, str]:
        found: dict[str, str] = {}
        for point in self._points.values():
            found.setdefault(point.document, point.title)
        return found

    def iter_texts(self) -> list[StoredChunk]:
        chunks: list[StoredChunk] = []
        for point in self._points.values():
            chunk = _stored_chunk(point.id, _payload(point))
            if chunk is not None:
                chunks.append(chunk)
        return chunks

    def _load(self, path: Path) -> None:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("Локальный индекс не прочитан и будет собран заново: %s", exc)
            return
        if not isinstance(payload, dict) or payload.get("version") != _LOCAL_VERSION:
            logger.warning("Локальный индекс неизвестной версии, файл пропущен")
            return
        raw_points = payload.get("points")
        if not isinstance(raw_points, list):
            logger.warning("В локальном индексе нет списка points")
            return
        dimension = payload.get("dimension")
        if not isinstance(dimension, int):
            return
        for item in raw_points:
            point = _point_from_json(item, dimension)
            if point is None:
                self._points.clear()
                self._dimension = None
                return
            self._points[point.id] = point
        self._dimension = dimension if self._points else None

    def _save(self) -> None:
        if self._path is None:
            return
        payload = {
            "version": _LOCAL_VERSION,
            "dimension": self._dimension,
            "points": [_point_to_json(point) for point in self._points.values()],
        }
        self._path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self._path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        temporary.replace(self._path)


class QdrantVectorStore:
    """REST-клиент Qdrant. Коллекция хранит один безымянный вектор."""

    def __init__(self, base_url: str, collection: str, timeout_seconds: float) -> None:
        self.base_url = base_url.rstrip("/")
        self.collection = collection
        self._timeout = timeout_seconds
        self._client: httpx.Client | None = None
        self._client_lock = threading.Lock()
        self._titles: dict[str, str] | None = None

    def close(self) -> None:
        if self._client is not None:
            self._client.close()
            self._client = None

    def search(self, vector: list[float], limit: int) -> list[VectorHit]:
        if limit <= 0 or not vector or self.vector_size() is None:
            return []
        body = self._request(
            "POST",
            f"/collections/{quote(self.collection)}/points/search",
            {"vector": vector, "limit": limit, "with_payload": True},
        )
        return parse_search_hits(body)

    def count(self) -> int:
        if self.vector_size() is None:
            return 0
        body = self._request(
            "POST",
            f"/collections/{quote(self.collection)}/points/count",
            {"exact": True},
        )
        return parse_count(body)

    def vector_size(self) -> int | None:
        status, body = self._raw("GET", f"/collections/{quote(self.collection)}")
        if status == 404:
            return None
        if status >= 400 or not isinstance(body, dict):
            raise VectorStoreError(f"Qdrant не отдал коллекцию, HTTP {status}")
        return parse_vector_size(body)

    def fingerprints(self) -> dict[str, tuple[str, str]]:
        if self.vector_size() is None:
            return {}
        found: dict[str, tuple[str, str]] = {}
        offset: Any = None
        while True:
            payload: dict[str, Any] = {
                "limit": 256,
                "with_payload": True,
                "with_vector": False,
            }
            if offset is not None:
                payload["offset"] = offset
            body = self._request(
                "POST",
                f"/collections/{quote(self.collection)}/points/scroll",
                payload,
            )
            points, offset = parse_scroll_page(body)
            for point_id, content_hash, model in points:
                found[point_id] = (content_hash, model)
            if offset is None:
                return found

    def ensure(self, dimension: int) -> None:
        current = self.vector_size()
        if current is None:
            self._create(dimension)
            return
        if current != dimension:
            raise VectorStoreError(
                f"Коллекция {self.collection} имеет размерность {current}, а не {dimension}"
            )

    def reset(self, dimension: int) -> None:
        self._titles = None
        self._raw("DELETE", f"/collections/{quote(self.collection)}")
        self._create(dimension)

    def upsert(self, points: list[IndexPoint]) -> None:
        self._titles = None
        for start in range(0, len(points), 64):
            batch = points[start : start + 64]
            self._request(
                "PUT",
                f"/collections/{quote(self.collection)}/points",
                {"points": [_qdrant_point(point) for point in batch]},
                params={"wait": "true"},
            )

    def delete_except(self, keep_ids: set[str]) -> None:
        self._titles = None
        if self.vector_size() is None:
            return
        stale: list[str] = []
        offset: Any = None
        while True:
            payload: dict[str, Any] = {"limit": 256, "with_payload": False, "with_vector": False}
            if offset is not None:
                payload["offset"] = offset
            body = self._request(
                "POST",
                f"/collections/{quote(self.collection)}/points/scroll",
                payload,
            )
            result = body.get("result")
            if not isinstance(result, dict) or not isinstance(result.get("points"), list):
                raise VectorStoreError("Неизвестный формат прокрутки Qdrant")
            for item in result["points"]:
                if isinstance(item, dict) and item.get("id") is not None:
                    point_id = str(item["id"])
                    if point_id not in keep_ids:
                        stale.append(point_id)
            offset = result.get("next_page_offset")
            if offset is None:
                break
        for start in range(0, len(stale), 256):
            self._request(
                "POST",
                f"/collections/{quote(self.collection)}/points/delete",
                {"points": stale[start : start + 256]},
                params={"wait": "true"},
            )

    def titles(self) -> dict[str, str]:
        if self._titles is not None:
            return dict(self._titles)
        if self.vector_size() is None:
            return {}
        found: dict[str, str] = {}
        offset: Any = None
        while True:
            payload: dict[str, Any] = {"limit": 256, "with_payload": True, "with_vector": False}
            if offset is not None:
                payload["offset"] = offset
            body = self._request(
                "POST",
                f"/collections/{quote(self.collection)}/points/scroll",
                payload,
            )
            result = body.get("result")
            if not isinstance(result, dict) or not isinstance(result.get("points"), list):
                raise VectorStoreError("Неизвестный формат прокрутки Qdrant")
            for item in result["points"]:
                point_payload = item.get("payload") if isinstance(item, dict) else None
                if not isinstance(point_payload, dict):
                    continue
                document = point_payload.get("document")
                if not isinstance(document, str) or document in found:
                    continue
                title = point_payload.get("title")
                found[document] = title if isinstance(title, str) else ""
            offset = result.get("next_page_offset")
            if offset is None:
                break
        self._titles = found
        return dict(found)

    def iter_texts(self) -> list[StoredChunk]:
        """Прочитать payload без векторов. Схема коллекции не меняется."""
        if self.vector_size() is None:
            return []
        found: list[StoredChunk] = []
        offset: Any = None
        while True:
            payload: dict[str, Any] = {"limit": 256, "with_payload": True, "with_vector": False}
            if offset is not None:
                payload["offset"] = offset
            body = self._request(
                "POST",
                f"/collections/{quote(self.collection)}/points/scroll",
                payload,
            )
            result = body.get("result")
            if not isinstance(result, dict) or not isinstance(result.get("points"), list):
                raise VectorStoreError("Неизвестный формат прокрутки Qdrant")
            for item in result["points"]:
                if not isinstance(item, dict) or item.get("id") is None:
                    continue
                point_payload = item.get("payload")
                if not isinstance(point_payload, dict):
                    continue
                chunk = _stored_chunk(str(item["id"]), point_payload)
                if chunk is not None:
                    found.append(chunk)
            offset = result.get("next_page_offset")
            if offset is None:
                break
        return found

    def _create(self, dimension: int) -> None:
        self._titles = None
        self._request(
            "PUT",
            f"/collections/{quote(self.collection)}",
            {"vectors": {"size": dimension, "distance": "Cosine"}},
        )

    def _request(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
        params: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        status, body = self._raw(method, path, payload, params)
        if status >= 400 or not isinstance(body, dict):
            raise VectorStoreError(f"Qdrant вернул HTTP {status} на {method} {path}")
        if body.get("status") not in (None, "ok"):
            raise VectorStoreError(f"Qdrant вернул статус {body.get('status')}")
        return body

    def _raw(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
        params: dict[str, str] | None = None,
    ) -> tuple[int, Any]:
        try:
            response = self._http().request(method, f"{self.base_url}{path}", json=payload, params=params)
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            raise VectorStoreError(
                f"Qdrant недоступен по адресу {self.base_url}",
                unavailable=True,
            ) from exc
        if response.status_code == 404:
            return 404, None
        try:
            body = response.json()
        except ValueError:
            body = None
        return response.status_code, body

    def _http(self) -> httpx.Client:
        client = self._client
        if client is not None:
            return client
        with self._client_lock:
            if self._client is None:
                # Системный прокси Windows не должен перехватывать локальный Qdrant:
                # иначе вместо отказа соединения приходит пустой HTTP 503.
                self._client = httpx.Client(timeout=self._timeout, trust_env=False)
            return self._client


def build_vector_store(settings: Settings) -> VectorStore:
    """Выбрать хранилище по настройкам."""
    if settings.vector_store == "local":
        return LocalVectorStore(settings.data_dir / "local-index.json")
    if settings.vector_store == "qdrant":
        return QdrantVectorStore(
            settings.qdrant_url,
            settings.qdrant_collection,
            settings.request_timeout_seconds,
        )
    raise ConfigurationError(f"Неизвестное хранилище векторов: {settings.vector_store}")


def parse_vector_size(payload: dict[str, Any]) -> int:
    """Достать размерность одного безымянного вектора. Именованные векторы не угадываются."""
    try:
        vectors = payload["result"]["config"]["params"]["vectors"]
    except (KeyError, TypeError) as exc:
        raise VectorStoreError("В ответе Qdrant нет config.params.vectors") from exc
    if not isinstance(vectors, dict) or "size" not in vectors:
        raise VectorStoreError(
            "Коллекция использует именованные векторы. Этот клиент создаёт один безымянный вектор."
        )
    size = vectors["size"]
    if not isinstance(size, int) or size <= 0:
        raise VectorStoreError("Qdrant вернул пустую размерность вектора")
    return size


def parse_count(payload: dict[str, Any]) -> int:
    try:
        count = payload["result"]["count"]
    except (KeyError, TypeError) as exc:
        raise VectorStoreError("В ответе Qdrant нет result.count") from exc
    if not isinstance(count, int) or count < 0:
        raise VectorStoreError("Qdrant вернул некорректное число фрагментов")
    return count


def parse_search_hits(payload: dict[str, Any]) -> list[VectorHit]:
    result = payload.get("result")
    if not isinstance(result, list):
        raise VectorStoreError("Неизвестный формат ответа поиска Qdrant: result не список")
    hits: list[VectorHit] = []
    for item in result:
        if not isinstance(item, dict):
            raise VectorStoreError("Элемент поиска Qdrant не является объектом")
        score = item.get("score")
        payload_item = item.get("payload")
        if not isinstance(score, (int, float)):
            raise VectorStoreError("Элемент поиска Qdrant не содержит score")
        if not isinstance(payload_item, dict):
            raise VectorStoreError("Элемент поиска Qdrant не содержит payload")
        text = payload_item.get("text")
        document = payload_item.get("document")
        if not isinstance(text, str) or not isinstance(document, str):
            raise VectorStoreError("Во фрагменте Qdrant нет текста или имени документа")
        hits.append(
            VectorHit(
                document=document,
                snippet=text,
                score=float(score),
                category=str(payload_item.get("category", "")),
                title=str(payload_item.get("title", "")),
                headings=str(payload_item.get("headings", "")),
                point_id="" if item.get("id") is None else str(item["id"]),
            )
        )
    return hits


def parse_scroll_page(payload: dict[str, Any]) -> tuple[list[tuple[str, str, str]], Any]:
    """Вернуть отпечатки страницы и смещение следующей. None означает конец."""
    result = payload.get("result")
    if not isinstance(result, dict) or not isinstance(result.get("points"), list):
        raise VectorStoreError("Неизвестный формат прокрутки Qdrant")
    fingerprints: list[tuple[str, str, str]] = []
    for item in result["points"]:
        if not isinstance(item, dict) or item.get("id") is None:
            raise VectorStoreError("Точка Qdrant не содержит id")
        point_payload = item.get("payload")
        if not isinstance(point_payload, dict):
            raise VectorStoreError("Точка Qdrant не содержит payload")
        content_hash = point_payload.get("content_hash")
        model = point_payload.get("embedding_model")
        if not isinstance(content_hash, str) or not isinstance(model, str):
            raise VectorStoreError("В точке Qdrant нет content_hash или embedding_model")
        fingerprints.append((str(item["id"]), content_hash, model))
    return fingerprints, result.get("next_page_offset")


def _qdrant_point(point: IndexPoint) -> dict[str, Any]:
    return {
        "id": point.id,
        "vector": point.vector,
        "payload": _payload(point),
    }


def _stored_chunk(point_id: str, payload: dict[str, Any]) -> StoredChunk | None:
    text = payload.get("text")
    document = payload.get("document")
    if not isinstance(text, str) or not isinstance(document, str) or not text:
        return None
    return StoredChunk(
        id=point_id,
        document=document,
        text=text,
        category=str(payload.get("category", "")),
        title=str(payload.get("title", "")),
        headings=str(payload.get("headings", "")),
    )


def _payload(point: IndexPoint) -> dict[str, Any]:
    return {
        "document": point.document,
        "text": point.text,
        "category": point.category,
        "title": point.title,
        "headings": point.headings,
        "content_hash": point.content_hash,
        "embedding_model": point.embedding_model,
        "chunk_index": point.chunk_index,
    }


def _hit(point: IndexPoint, score: float) -> VectorHit:
    return VectorHit(
        document=point.document,
        snippet=point.text,
        score=score,
        category=point.category,
        title=point.title,
        headings=point.headings,
        point_id=point.id,
    )


def _cosine(left: list[float], right: list[float]) -> float:
    if len(left) != len(right) or not left:
        return 0.0
    dot = 0.0
    left_norm = 0.0
    right_norm = 0.0
    for left_value, right_value in zip(left, right, strict=True):
        dot += left_value * right_value
        left_norm += left_value * left_value
        right_norm += right_value * right_value
    if left_norm == 0.0 or right_norm == 0.0:
        return 0.0
    return dot / math.sqrt(left_norm * right_norm)


def _point_to_json(point: IndexPoint) -> dict[str, Any]:
    return {"id": point.id, "vector": point.vector, **_payload(point)}


def _point_from_json(item: Any, dimension: int) -> IndexPoint | None:
    if not isinstance(item, dict):
        return None
    vector = item.get("vector")
    if not isinstance(vector, list) or len(vector) != dimension:
        return None
    try:
        return IndexPoint(
            id=str(item["id"]),
            vector=[float(value) for value in vector],
            document=str(item["document"]),
            text=str(item["text"]),
            category=str(item.get("category", "")),
            title=str(item.get("title", "")),
            headings=str(item.get("headings", "")),
            content_hash=str(item["content_hash"]),
            embedding_model=str(item["embedding_model"]),
            chunk_index=int(item.get("chunk_index", 0)),
        )
    except (KeyError, TypeError, ValueError):
        return None
