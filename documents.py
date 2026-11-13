"""Чтение базы знаний и нарезка на фрагменты.

Архив knowledge-base.zip содержит Markdown. Платформа кладёт его в DATA_DIR
на время проверки, в сабмит его включать не нужно.

CHUNKER=common — единственное значение, которое описано в учебном примере.
Другие режимы нарезки здесь не подставляются.
"""

from __future__ import annotations

import hashlib
import re
import uuid
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from errors import ConfigurationError, KnowledgeBaseError

SUPPORTED_SUFFIXES = {".md", ".txt"}
COMMON_CHUNKER = "common"
COMMON_CHUNK_CHARS = 1200
COMMON_OVERLAP_CHARS = 200
_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_POINT_NAMESPACE = uuid.UUID("c0ffee00-0000-4000-8000-000000000001")


@dataclass(frozen=True, slots=True)
class KnowledgeDocument:
    """Исходный файл базы до разбиения на фрагменты."""

    name: str
    text: str
    category: str
    title: str


@dataclass(frozen=True, slots=True)
class TextChunk:
    """Фрагмент, который ещё помнит исходный файл и место в его структуре."""

    document: str
    category: str
    title: str
    headings: str
    index: int
    text: str

    @property
    def content_hash(self) -> str:
        return hashlib.sha256(self.text.encode("utf-8")).hexdigest()

    @property
    def point_id(self) -> str:
        """Стабильный идентификатор: тот же файл и тот же номер дают тот же id."""
        return str(uuid.uuid5(_POINT_NAMESPACE, f"{self.document}:{self.index}"))


def load_knowledge_documents(path: Path) -> list[KnowledgeDocument]:
    """Прочитать поддерживаемые файлы из ZIP в порядке имён."""
    if not path.is_file():
        raise KnowledgeBaseError(f"База знаний не найдена: {path}")

    documents: list[KnowledgeDocument] = []
    try:
        with zipfile.ZipFile(path) as archive:
            names = sorted(name for name in archive.namelist() if _is_supported(name))
            for name in names:
                text = archive.read(name).decode("utf-8-sig", errors="replace").strip()
                if text:
                    documents.append(
                        KnowledgeDocument(
                            name=name,
                            text=text,
                            category=_category(name),
                            title=_title(name, text),
                        )
                    )
    except zipfile.BadZipFile as exc:
        raise KnowledgeBaseError(f"Файл базы знаний не является ZIP: {path}") from exc

    if not documents:
        raise KnowledgeBaseError("В архиве базы знаний нет непустых файлов .md или .txt")
    return documents


def find_knowledge_base(data_dir: Path, *, strict: bool = False) -> Path | None:
    """Найти архив базы, если он уже лежит локально. Не скачивает его.

    strict=True используется, когда DATA_DIR задан явно: архив ищется
    только в этом каталоге. Без явного DATA_DIR сохраняется прежний
    запасной поиск в текущем каталоге.
    """
    names = ("knowledge-base.zip", "knowledge_base.zip", "kb.zip")
    return _first_existing(data_dir, names, strict=strict)


def input_directories(data_dir: Path, *, strict: bool) -> list[Path]:
    """Каталоги, где можно искать входные файлы."""
    if strict:
        return [data_dir]
    return [data_dir, Path.cwd() / data_dir, Path.cwd()]


def _first_existing(data_dir: Path, names: tuple[str, ...], *, strict: bool) -> Path | None:
    seen: set[Path] = set()
    for root in input_directories(data_dir, strict=strict):
        for name in names:
            candidate = (root / name).resolve()
            if candidate in seen:
                continue
            seen.add(candidate)
            if candidate.is_file():
                return candidate
    return None


def chunk_documents(
    documents: list[KnowledgeDocument],
    *,
    chunker: str,
    max_chars: int = COMMON_CHUNK_CHARS,
    overlap: int = COMMON_OVERLAP_CHARS,
) -> list[TextChunk]:
    """Нарезать документы. Неизвестный CHUNKER не заменяется другим алгоритмом."""
    if chunker != COMMON_CHUNKER:
        raise ConfigurationError(
            f"Известен только CHUNKER={COMMON_CHUNKER}. Получено {chunker or 'пусто'}."
        )
    if max_chars < 40:
        raise ConfigurationError("Размер фрагмента меньше 40 символов")
    overlap = min(max(overlap, 0), max_chars // 4)

    chunks: list[TextChunk] = []
    for document in documents:
        sections = _sections(document.text)
        piece_index = 0
        for headings, body in sections:
            for piece in _split_body(body, max_chars=max_chars, overlap=overlap):
                text = f"{headings}\n\n{piece}" if headings else piece
                chunks.append(
                    TextChunk(
                        document=document.name,
                        category=document.category,
                        title=document.title,
                        headings=headings,
                        index=piece_index,
                        text=text.strip(),
                    )
                )
                piece_index += 1
    return chunks


def _is_supported(name: str) -> bool:
    if name.endswith("/") or name.startswith("__MACOSX/"):
        return False
    return PurePosixPath(name).suffix.lower() in SUPPORTED_SUFFIXES


def _category(name: str) -> str:
    parts = PurePosixPath(name).parts
    if len(parts) >= 2:
        return parts[0]
    return "root"


def _title(name: str, text: str) -> str:
    for line in text.splitlines():
        match = _HEADING.match(line.strip())
        if match:
            return match.group(2).strip()
    return PurePosixPath(name).stem


def _sections(text: str) -> list[tuple[str, str]]:
    """Разрезать Markdown по заголовкам и сохранить путь заголовков."""
    stack: list[tuple[int, str]] = []
    buffer: list[str] = []
    sections: list[tuple[str, str]] = []
    current = ""

    def flush() -> None:
        body = "\n".join(buffer).strip()
        buffer.clear()
        if body:
            sections.append((current, body))

    for line in text.splitlines():
        match = _HEADING.match(line.strip())
        if match is None:
            buffer.append(line)
            continue
        flush()
        level = len(match.group(1))
        title = match.group(2).strip()
        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, title))
        current = " / ".join(item for _, item in stack)
    flush()
    return sections


def _split_body(body: str, *, max_chars: int, overlap: int) -> list[str]:
    paragraphs = [part.strip() for part in re.split(r"\n\s*\n", body) if part.strip()]
    pieces: list[str] = []
    current: list[str] = []
    current_len = 0

    def emit(parts: list[str]) -> None:
        text = "\n\n".join(parts).strip()
        if text:
            pieces.append(text)

    for paragraph in paragraphs:
        units = _units(paragraph, max_chars=max_chars, overlap=overlap)
        for unit in units:
            extra = len(unit) + (2 if current else 0)
            if current and current_len + extra > max_chars:
                emit(current)
                current = _tail(current, overlap)
                current_len = _joined_len(current)
                extra = len(unit) + (2 if current else 0)
            current.append(unit)
            current_len += extra
    emit(current)
    return pieces


def _units(paragraph: str, *, max_chars: int, overlap: int) -> list[str]:
    if len(paragraph) <= max_chars:
        return [paragraph]
    lines = paragraph.splitlines()
    if len(lines) > 1 and all(len(line) <= max_chars for line in lines):
        return lines
    return _windows(paragraph, max_chars=max_chars, overlap=overlap)


def _windows(text: str, *, max_chars: int, overlap: int) -> list[str]:
    step = max(1, max_chars - overlap)
    parts: list[str] = []
    start = 0
    while start < len(text):
        parts.append(text[start : start + max_chars])
        if start + max_chars >= len(text):
            break
        start += step
    return parts


def _tail(parts: list[str], overlap: int) -> list[str]:
    if overlap <= 0:
        return []
    chosen: list[str] = []
    size = 0
    for part in reversed(parts):
        extra = len(part) + (2 if chosen else 0)
        if chosen and size + extra > overlap:
            break
        if not chosen and len(part) > overlap:
            return [part[-overlap:]]
        chosen.append(part)
        size += extra
    chosen.reverse()
    return chosen


def _joined_len(parts: list[str]) -> int:
    if not parts:
        return 0
    return sum(len(part) for part in parts) + 2 * (len(parts) - 1)
