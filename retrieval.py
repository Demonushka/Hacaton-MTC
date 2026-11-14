"""Поиск фрагментов базы знаний.

Консультант спрашивает фрагменты по последней реплике. Пустой результат
означает, что подходящих фрагментов нет: модель в этом случае не должна
достраивать факты. Генерация ответа и реранкер к этому модулю не подключены.

При HYBRID_SEARCH_ENABLED к векторной выдаче добавляется локальный BM25
по уже сохранённому тексту. Списки объединяются через RRF. Сырой косинус
и балл BM25 не складываются. Вопросительные слова выбрасываются только
из запроса BM25, не из текстов фрагментов и не из векторного канала.
"""

from __future__ import annotations

import logging
import math
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from config import Settings
from documents import TextChunk, chunk_documents, load_knowledge_documents
from errors import ConfigurationError, LLMError, VectorStoreError
from llm_client import LLMClient
from vector_store import IndexPoint, StoredChunk, VectorHit, VectorStore, build_vector_store

logger = logging.getLogger(__name__)

EMBED_BATCH = 8
RRF_K = 60
_BM25_K1 = 1.5
_BM25_B = 0.75
_CYRILLIC_WORD = re.compile(r"[А-Яа-яЁё]{3,16}")
_TOKEN = re.compile(r"[0-9A-Za-zА-Яа-яЁё]+")
# Только запрос BM25. В текстах фрагментов эти слова остаются.
_BM25_QUERY_STOPWORDS = frozenset(
    {
        "что",
        "такое",
        "как",
        "ли",
        "какой",
        "какая",
        "какие",
        "какого",
        "кто",
        "где",
        "когда",
        "почему",
        "можно",
        "есть",
    }
)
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
    """Фасад поиска. Хранилище выбирается настройками.

    Состояние индекса задаёт solution.py. None значит, что готовность
    ещё не проверялась: пустой индекс тогда даёт пустой поиск.
    False значит, что индексация не удалась, и пустой поиск нельзя
    выдавать за отсутствие документов.
    """

    def __init__(
        self,
        settings: Settings,
        store: VectorStore | None = None,
        llm: LLMClient | None = None,
    ) -> None:
        self._settings = settings
        self._store = store if store is not None else build_vector_store(settings)
        self._llm = llm if llm is not None else LLMClient(settings)
        self._index_ready: bool | None = None
        self._index_failure = ""

    @property
    def embedding_model(self) -> str:
        return self._settings.embedding_model

    def note_index_ready(self) -> None:
        """Поиск разрешён: коллекция проверена и не пуста."""
        self._index_ready = True
        self._index_failure = ""

    def note_index_unavailable(self, reason: str) -> None:
        """Поиск запрещён. Причина не должна содержать ключ API."""
        self._index_ready = False
        self._index_failure = " ".join(reason.split()) or "индекс не готов"

    def collection_size(self) -> int:
        """Сколько фрагментов сейчас лежит в коллекции."""
        return self._store.count()

    def close(self) -> None:
        self._llm.close()
        close = getattr(self._store, "close", None)
        if close is not None:
            close()

    def set_run_deadline(self, deadline: float | None) -> None:
        """Передать общий предел времени клиенту эмбеддингов."""
        setter = getattr(self._llm, "set_run_deadline", None)
        if callable(setter):
            setter(deadline)

    def begin_question(self, budget_seconds: float) -> None:
        """Ограничить эмбеддинг одного вопроса тем же бюджетом, что и генерацию."""
        begin = getattr(self._llm, "begin_question", None)
        if callable(begin):
            begin(budget_seconds)

    def end_question(self) -> None:
        end = getattr(self._llm, "end_question", None)
        if callable(end):
            end()

    def retrieve(self, query: str) -> list[RetrievedChunk]:
        """Найти фрагменты.

        Пустой список — это успешный поиск без подходящих документов.
        Ошибка эмбеддингов или хранилища пробрасывается: её нельзя
        путать с пустым результатом. Неготовый индекс тоже ошибка.
        """
        if self._index_ready is False:
            raise VectorStoreError(
                f"Поиск по базе недоступен: {self._index_failure}",
                unavailable=True,
            )
        cleaned = query.strip()
        if not cleaned:
            return []
        if self._store.count() == 0:
            if self._index_ready is True:
                raise VectorStoreError("Коллекция пуста после отметки готовности индекса", unavailable=True)
            return []
        vector_hits = self._vector_hits(cleaned)
        if not self._settings.hybrid_search_enabled:
            return _as_chunks(vector_hits)
        try:
            text_hits = bm25_search(cleaned, self._store.iter_texts(), self._settings.top_k)
        except Exception as exc:
            logger.warning("Текстовый поиск не выполнен, оставлена векторная выдача: %s", exc)
            return _as_chunks(vector_hits)
        if not text_hits:
            return _as_chunks(vector_hits)
        if not vector_hits:
            return _as_chunks(text_hits)
        return _as_chunks(reciprocal_rank_fusion(vector_hits, text_hits, self._settings.top_k))

    def _vector_hits(self, query: str) -> list[VectorHit]:
        """Прежний векторный поиск: одно эмбеддинговое обращение и TOP_K совпадений.

        Аббревиатура вроде «АСКУЭ» часто есть только в имени файла,
        а не в тексте. Название такого документа добавляется к запросу,
        и дальше работает тот же векторный поиск.
        """
        vector = self._embed([expand_query(query, self._store.titles())])[0]
        return self._store.search(vector, self._settings.top_k)

    def supplement_commercial_losses(
        self,
        query: str,
        sources: Sequence[RetrievedChunk],
    ) -> list[RetrievedChunk]:
        """Добавить недостающие ограничения продукта, не трогая уже найденное.

        Срабатывает только на вопросе о коммерческих потерях и только для
        условий, которых нет в текущем контексте. Число результатов TOP_K
        не меняется: фрагменты дописываются следом.
        """
        try:
            stored = self._store.iter_texts()
        except Exception as exc:
            logger.warning("Дополнение по коммерческим потерям недоступно: %s", exc)
            return []
        return commercial_loss_supplements(query, sources, stored)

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


def tokenize(text: str) -> list[str]:
    """Слова и обозначения без пунктуации. Регистр не различается.

    Русские и латинские слова, цифры и смешанные обозначения остаются.
    Короткие технические токены вроде «АСКУЭ» не выбрасываются.
    Вопросительные слова здесь не удаляются: это общий разбор текста.
    """
    return [match.group(0).casefold() for match in _TOKEN.finditer(text)]


def bm25_query_tokens(query: str) -> list[str]:
    """Токены запроса BM25 без вопросительных слов.

    Аббревиатуры, числа, английские слова и обозначения оборудования
    сохраняются. Если после фильтра ничего не осталось, поиск по тексту
    ничего не возвращает и RRF оставляет векторную выдачу.
    """
    return [token for token in tokenize(query) if token not in _BM25_QUERY_STOPWORDS]


def bm25_search(query: str, chunks: list[StoredChunk], limit: int) -> list[VectorHit]:
    """Ранжировать уже сохранённые тексты. Новых эмбеддингов и индекса не требуется."""
    if limit <= 0 or not chunks:
        return []
    query_counts = Counter(bm25_query_tokens(query))
    if not query_counts:
        return []
    documents = [tokenize(chunk.text) for chunk in chunks]
    lengths = [len(tokens) for tokens in documents]
    average = sum(lengths) / len(lengths)
    if average <= 0:
        return []
    document_frequency: Counter[str] = Counter()
    for tokens in documents:
        document_frequency.update(set(tokens))
    total = len(chunks)
    scored: list[tuple[float, StoredChunk]] = []
    for chunk, tokens, length in zip(chunks, documents, lengths, strict=True):
        if not tokens:
            continue
        frequency = Counter(tokens)
        score = 0.0
        for term, repeats in query_counts.items():
            found = frequency.get(term, 0)
            if found == 0:
                continue
            rarity = document_frequency[term]
            idf = math.log(1.0 + (total - rarity + 0.5) / (rarity + 0.5))
            denominator = found + _BM25_K1 * (1.0 - _BM25_B + _BM25_B * length / average)
            score += idf * (found * (_BM25_K1 + 1.0) / denominator) * repeats
        if score > 0.0:
            scored.append((score, chunk))
    scored.sort(key=lambda item: (-item[0], item[1].id))
    return [_hit_from_chunk(chunk, score) for score, chunk in scored[:limit]]


def reciprocal_rank_fusion(
    vector_hits: list[VectorHit],
    text_hits: list[VectorHit],
    limit: int,
    *,
    k: int = RRF_K,
) -> list[VectorHit]:
    """Объединить два рейтинга. Ранг начинается с 1, одинаковые фрагменты не повторяются."""
    if limit <= 0:
        return []
    scores: dict[str, float] = {}
    first_seen: dict[str, int] = {}
    chosen: dict[str, VectorHit] = {}
    cursor = 0
    for hits in (vector_hits, text_hits):
        seen_here: set[str] = set()
        for rank, hit in enumerate(hits, start=1):
            key = _hit_key(hit)
            if key in seen_here:
                continue
            seen_here.add(key)
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank)
            if key not in chosen:
                chosen[key] = hit
                first_seen[key] = cursor
                cursor += 1
    ordered = sorted(chosen, key=lambda key: (-scores[key], first_seen[key], key))
    return [
        VectorHit(
            document=chosen[key].document,
            snippet=chosen[key].snippet,
            score=scores[key],
            category=chosen[key].category,
            title=chosen[key].title,
            headings=chosen[key].headings,
            point_id=chosen[key].point_id,
        )
        for key in ordered[:limit]
    ]


_LOSS_TOPIC = re.compile(r"коммерческ\w*\s+потер|хищен", re.IGNORECASE)
_INDUSTRY_HEADING = "не подходит промышленным"
_SALES_HEADING = "не подходит энергосбытовым"
_MAX_LOSS_SUPPLEMENTS = 3


def is_commercial_loss_question(text: str) -> bool:
    """Вопрос о продукте поиска коммерческих потерь, а не о смежной теме."""
    return _LOSS_TOPIC.search(_fold(text)) is not None


def loss_conditions_in(text: str) -> set[str]:
    """Какие ограничения применимости уже есть в одном фрагменте."""
    folded = _fold(text)
    found: set[str] = set()
    if "не подходит промышленным" in folded or "нет задачи искать хищения" in folded:
        found.add("industry")
    if (
        "не подходит энергосбытов" in folded
        or "энергосбытовым компаниям не предлагается" in folded
        or "без сетевых организаций" in folded
    ):
        found.add("sales")
    if "на балансе" in folded and "сетев" in folded:
        found.add("exception")
    return found


def commercial_loss_supplements(
    query: str,
    sources: Sequence[RetrievedChunk],
    stored: Sequence[StoredChunk],
) -> list[RetrievedChunk]:
    """Вернуть только недостающие фрагменты ограничений.

    Пустой список значит, что вопрос не об этом продукте или условия уже
    переданы. Исходная выдача не заменяется и не обрезается.
    """
    if not is_commercial_loss_question(query):
        return []
    present: set[str] = set()
    seen = set()
    for source in sources:
        present |= loss_conditions_in(f"{source.headings}\n{source.snippet}")
        seen.add(_fragment_key(source.document, source.headings, source.snippet))
    needed = {"industry", "sales", "exception"} - present
    if not needed:
        logger.info("Коммерческие потери: ограничения уже в контексте, дополнение не нужно")
        return []

    industry = _loss_chunk_by_heading(stored, _INDUSTRY_HEADING)
    sales = _loss_chunk_by_heading(stored, _SALES_HEADING)
    added: list[RetrievedChunk] = []
    if "industry" in needed:
        _append_loss_chunk(added, seen, industry, "ограничение для промышленности")
    if "sales" in needed or "exception" in needed:
        _append_loss_chunk(added, seen, sales, "ограничение для энергосбыта и исключение про баланс")
    if not added:
        logger.warning(
            "Коммерческие потери: не найдены фрагменты для условий %s",
            ", ".join(sorted(needed)),
        )
        return []
    logger.info(
        "Коммерческие потери: добавлены фрагменты %s",
        [chunk.headings for chunk in added],
    )
    return added[:_MAX_LOSS_SUPPLEMENTS]


def _append_loss_chunk(
    added: list[RetrievedChunk],
    seen: set[str],
    chunk: StoredChunk | None,
    label: str,
) -> None:
    if chunk is None:
        logger.warning("Коммерческие потери: в базе нет фрагмента «%s»", label)
        return
    key = _fragment_key(chunk.document, chunk.headings, chunk.text)
    if key in seen:
        logger.info("Коммерческие потери: фрагмент «%s» уже в контексте", chunk.headings)
        return
    seen.add(key)
    added.append(
        RetrievedChunk(
            document=chunk.document,
            snippet=chunk.text,
            score=None,
            category=chunk.category,
            title=chunk.title,
            headings=chunk.headings,
        )
    )


def _loss_chunk_by_heading(stored: Sequence[StoredChunk], marker: str) -> StoredChunk | None:
    folded_marker = _fold(marker)
    for chunk in stored:
        if folded_marker in _fold(chunk.headings):
            return chunk
    return None


def _fragment_key(document: str, headings: str, text: str) -> str:
    return _fold(f"{document}\n{headings}\n{text}")


def _fold(text: str) -> str:
    return text.lower().replace("ё", "е")


def _hit_key(hit: VectorHit) -> str:
    if hit.point_id:
        return hit.point_id
    return f"{hit.document}\n{hit.snippet}"


def _hit_from_chunk(chunk: StoredChunk, score: float) -> VectorHit:
    return VectorHit(
        document=chunk.document,
        snippet=chunk.text,
        score=score,
        category=chunk.category,
        title=chunk.title,
        headings=chunk.headings,
        point_id=chunk.id,
    )


def _as_chunks(hits: list[VectorHit]) -> list[RetrievedChunk]:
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
