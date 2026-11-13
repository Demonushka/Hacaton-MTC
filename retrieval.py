"""Поиск фрагментов базы знаний.

Консультант спрашивает фрагменты по последней реплике. Пустой результат
означает, что подходящих фрагментов нет: модель в этом случае не должна
достраивать факты. Генерация ответа и реранкер к этому модулю не подключены.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from config import Settings
from documents import TextChunk, chunk_documents, load_knowledge_documents
from errors import ConfigurationError, LLMError, VectorStoreError
from llm_client import LLMClient
from vector_store import IndexPoint, VectorStore, build_vector_store

logger = logging.getLogger(__name__)

EMBED_BATCH = 8
_CYRILLIC_WORD = re.compile(r"[А-Яа-яЁё]{3,16}")
_TRANSLIT = {
    "а": "a",
    "б": "b",
    "в": "v",
    "г": "g",
    "д": "d",
    "е": "e",
    "ё": "e",
    "ж": "zh",
    "з": "z",
    "и": "i",
    "й": "y",
    "к": "k",
    "л": "l",
    "м": "m",
    "н": "n",
    "о": "o",
    "п": "p",
    "р": "r",
    "с": "s",
    "т": "t",
    "у": "u",
    "ф": "f",
    "х": "h",
    "ц": "ts",
    "ч": "ch",
    "ш": "sh",
    "щ": "sch",
    "ъ": "",
    "ы": "y",
    "ь": "",
    "э": "e",
    "ю": "yu",
    "я": "ya",
}


@dataclass(frozen=True, slots=True)
class RetrievedChunk:
    document: str
    snippet: str
    score: float | None = None
    category: str = ""
    title: str = ""
    headings: str = ""


@dataclass(frozen=True, slots=True)
class IndexReport:
    documents: int
    chunks: int
    dimension: int | None
    embedded: int
    reused: int
    stored: int


class Retriever:
    """Фасад поиска. Хранилище выбирается настройками."""

    def __init__(
        self,
        settings: Settings,
        store: VectorStore | None = None,
        llm: LLMClient | None = None,
    ) -> None:
        self._settings = settings
        self._store = store if store is not None else build_vector_store(settings)
        self._llm = llm if llm is not None else LLMClient(settings)

    def close(self) -> None:
        self._llm.close()
        close = getattr(self._store, "close", None)
        if close is not None:
            close()

    def retrieve(self, query: str) -> list[RetrievedChunk]:
        """Найти фрагменты. Пустой индекс и пустой запрос не обращаются к модели."""
        cleaned = query.strip()
        if not cleaned:
            return []
        try:
            if self._store.count() == 0:
                return []
            # Аббревиатура вроде «АСКУЭ» часто есть только в имени файла,
            # а не в тексте. Название такого документа добавляется к запросу,
            # и дальше работает тот же векторный поиск.
            vector = self._embed([expand_query(cleaned, self._store.titles())])[0]
            hits = self._store.search(vector, self._settings.top_k)
        except VectorStoreError as exc:
            if exc.unavailable:
                logger.warning("Поиск пропущен: %s", exc)
                return []
            raise
        return [
            RetrievedChunk(
                document=hit.document,
                snippet=hit.snippet,
                score=hit.score,
                category=hit.category,
                title=hit.title,
                headings=hit.headings,
            )
            for hit in hits
        ]

    def index_knowledge_base(self, path: Path) -> int:
        """Построить или обновить индекс и вернуть число хранимых фрагментов."""
        return self.index_details(path).stored

    def index_details(self, path: Path) -> IndexReport:
        """Проиндексировать архив. Неизменённые фрагменты не отправляются в модель."""
        if not self._settings.embedding_model:
            raise ConfigurationError("Не задана модель эмбеддингов")
        documents = load_knowledge_documents(path)
        chunks = chunk_documents(documents, chunker=self._settings.chunker)
        if not chunks:
            raise ConfigurationError("База знаний не дала ни одного фрагмента")

        model = self._settings.embedding_model
        known = self._store.fingerprints()
        pending = [
            chunk
            for chunk in chunks
            if known.get(chunk.point_id) != (chunk.content_hash, model)
        ]
        dimension = self._store.vector_size()
        embedded = 0

        if pending:
            vectors = self._embed([chunk.text for chunk in pending])
            dimension = _same_dimension(vectors)
            current = self._store.vector_size()
            if current not in (None, dimension):
                self._store.reset(dimension)
                vectors = self._embed([chunk.text for chunk in chunks])
                dimension = _same_dimension(vectors)
                pending = list(chunks)
            else:
                self._store.ensure(dimension)
            self._store.upsert(
                [_point(chunk, vector, model) for chunk, vector in zip(pending, vectors, strict=True)]
            )
            embedded = len(pending)
        elif dimension is None:
            raise ConfigurationError("Индекс пуст, а эмбеддинги не посчитаны")

        keep_ids = {chunk.point_id for chunk in chunks}
        self._store.delete_except(keep_ids)
        stored = self._store.count()
        return IndexReport(
            documents=len(documents),
            chunks=len(chunks),
            dimension=dimension,
            embedded=embedded,
            reused=len(chunks) - embedded,
            stored=stored,
        )

    def _embed(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), EMBED_BATCH):
            batch = texts[start : start + EMBED_BATCH]
            vectors.extend(_embed_batch(self._llm, batch))
        if len(vectors) != len(texts):
            raise LLMError("Сервис эмбеддингов вернул не все векторы")
        return vectors


def expand_query(query: str, catalog: dict[str, str]) -> str:
    """Добавить названия документов, на которые указывает аббревиатура запроса.

    Сопоставление идёт через транслит слова и токен имени файла:
    «АСКУЭ» -> askue -> 22-askue.md. Обычные слова в имена файлов не попадают,
    поэтому запрос без такой аббревиатуры не меняется. Каталог — это
    путь документа к его заголовку, без текста фрагментов.
    """
    titles = _matching_titles(query, catalog)
    if not titles:
        return query
    return query + "\n" + "\n".join(titles)


def _matching_titles(query: str, catalog: dict[str, str]) -> list[str]:
    wanted = {transliterate(token) for token in _CYRILLIC_WORD.findall(query)}
    wanted = {token for token in wanted if len(token) >= 3}
    if not wanted:
        return []
    titles: list[str] = []
    seen: set[str] = set()
    for document in sorted(catalog):
        if filename_tokens(document).isdisjoint(wanted):
            continue
        title = catalog[document].strip()
        if not title or title in seen:
            continue
        seen.add(title)
        titles.append(title)
        if len(titles) == 3:
            break
    return titles


def filename_tokens(document: str) -> set[str]:
    """Латинские части имени файла без номера раздела."""
    stem = PurePosixPath(document).stem.lower()
    return {
        part
        for part in re.split(r"[^a-z0-9]+", stem)
        if len(part) >= 3 and not part.isdigit()
    }


def transliterate(token: str) -> str:
    """Грубая латиница для сопоставления с именем файла, не для показа пользователю."""
    return "".join(_TRANSLIT.get(char, "") for char in token.lower())


def _embed_batch(llm: LLMClient, texts: list[str]) -> list[list[float]]:
    try:
        return llm.embed(texts)
    except LLMError as exc:
        if len(texts) == 1 or "HTTP 400" not in str(exc):
            raise
        middle = len(texts) // 2
        return _embed_batch(llm, texts[:middle]) + _embed_batch(llm, texts[middle:])


def _same_dimension(vectors: list[list[float]]) -> int:
    if not vectors or not vectors[0]:
        raise LLMError("Сервис эмбеддингов вернул пустой вектор")
    dimension = len(vectors[0])
    if any(len(vector) != dimension for vector in vectors):
        raise LLMError("Сервис эмбеддингов вернул векторы разной размерности")
    return dimension


def _point(chunk: TextChunk, vector: list[float], model: str) -> IndexPoint:
    return IndexPoint(
        id=chunk.point_id,
        vector=vector,
        document=chunk.document,
        text=chunk.text,
        category=chunk.category,
        title=chunk.title,
        headings=chunk.headings,
        content_hash=chunk.content_hash,
        embedding_model=model,
        chunk_index=chunk.index,
    )
