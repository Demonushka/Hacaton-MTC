"""Точка входа автоматической проверки Hack&Change 2026.

Платформа запускает этот файл как скрипт. Отдельной функции с согласованным
именем в регламенте нет: скрипт сам читает questions.csv и записывает
submission.csv в рабочий каталог.

Контракт входа: CSV UTF-8 с колонками id, question.
Контракт выхода: CSV UTF-8 с колонками id, answer, по одной строке на каждый id.
История между разными id не переносится. Диалог, если он есть, уже лежит
внутри question.

Веб-приложение вызывает тот же Consultant, а не копию этой логики.
"""

from __future__ import annotations

import csv
import logging
import sys
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from config import data_dir_was_set, get_settings
from consultant import (
    GENERATION_FAILED_ANSWER,
    NOT_READY_ANSWER,
    SEARCH_FAILED_ANSWER,
    Consultant,
)
from llm_client import PLATFORM_LIMIT_SECONDS, RUN_BUDGET_SECONDS
from documents import find_knowledge_base, input_directories
from logging_config import configure_logging
from retrieval import Retriever

logger = logging.getLogger(__name__)

ANSWER_LIMIT = 10_000


def find_questions(data_dir: Path, *, strict: bool = False) -> Path:
    """Найти входной CSV. Платформа использует questions.csv, пример — ещё и train.csv.

    При явном DATA_DIR файл берётся только оттуда. Иначе сохраняется
    прежний запасной поиск в текущем каталоге.
    """
    names = ("questions.csv", "train.csv")
    seen: set[Path] = set()
    for root in input_directories(data_dir, strict=strict):
        for name in names:
            candidate = (root / name).resolve()
            if candidate in seen:
                continue
            seen.add(candidate)
            if candidate.is_file():
                return candidate
    place = data_dir if strict else f"{data_dir} или текущий каталог"
    raise FileNotFoundError(f"Не найден questions.csv. Ожидался файл в {place}.")


def read_questions(path: Path) -> list[tuple[str, str]]:
    """Прочитать пары id и question. Повторяющиеся id делают сабмит недействительным."""
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or "id" not in reader.fieldnames or "question" not in reader.fieldnames:
            raise ValueError("В questions.csv нужны колонки id и question")
        rows = [
            (str(row["id"]).strip(), str(row["question"]))
            for row in reader
            if str(row.get("id", "")).strip()
        ]
    ids = [item_id for item_id, _ in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("В questions.csv повторяются id")
    if not rows:
        raise ValueError("В questions.csv нет вопросов")
    return rows


def render_answer(text: str) -> str:
    """Сделать ответ одной физической строкой CSV не длиннее лимита платформы."""
    collapsed = " ".join(text.split())
    if not collapsed:
        raise ValueError("Пустой ответ нельзя записывать в submission.csv")
    if len(collapsed) > ANSWER_LIMIT:
        return collapsed[:ANSWER_LIMIT].rstrip()
    return collapsed


_STUB_ANSWERS = frozenset(
    {
        render_answer(SEARCH_FAILED_ANSWER),
        render_answer(GENERATION_FAILED_ANSWER),
        render_answer(NOT_READY_ANSWER),
    }
)


def build_rows(
    questions: list[tuple[str, str]],
    answer_fn: Callable[[str], str],
) -> list[tuple[str, str]]:
    """Посчитать ответы, сохранив исходные id и исходный порядок.

    Сбой одного вопроса не останавливает остальные. Повторяющийся id
    делает весь вход недействительным и не записывается частично.
    Вопросы считаются параллельно, число потоков берётся из MAX_WORKERS.
    """
    seen: set[str] = set()
    for item_id, _question in questions:
        if item_id in seen:
            raise ValueError("В questions.csv повторяются id")
        seen.add(item_id)

    workers = _worker_count(len(questions))

    def _run(item: tuple[str, str]) -> str:
        item_id, question = item
        return _answer_one(item_id, question, answer_fn)

    if workers == 1:
        answers = [_run(item) for item in questions]
    else:
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="question") as pool:
            answers = list(pool.map(_run, questions))
    if len(answers) != len(questions):
        raise ValueError("Число ответов не совпало с числом вопросов")
    rows = [
        (item_id, answer)
        for (item_id, _question), answer in zip(questions, answers, strict=True)
    ]
    stubs = sum(1 for _item_id, answer in rows if answer in _STUB_ANSWERS)
    logger.info("Вопросов с технической заглушкой: %s из %s", stubs, len(rows))
    return rows


def _worker_count(question_count: int) -> int:
    """Сколько вопросов считать одновременно. Один вопрос поток не занимает."""
    if question_count <= 1:
        return 1
    return max(1, get_settings().max_workers)


def _answer_one(item_id: str, question: str, answer_fn: Callable[[str], str]) -> str:
    """Вернуть непустую ячейку. Ошибка поиска не подменяется отказом «в базе нет»."""
    started = time.perf_counter()
    try:
        try:
            text = answer_fn(question)
        except Exception as exc:
            logger.warning("Вопрос id=%s не обработан: %s", item_id, _safe_detail(exc))
            text = SEARCH_FAILED_ANSWER
        try:
            return render_answer(text)
        except ValueError:
            logger.warning("Вопрос id=%s вернул пустой ответ, записан технический ответ", item_id)
            return render_answer(SEARCH_FAILED_ANSWER)
    finally:
        logger.info(
            "Вопрос id=%s обработан за %.3f с",
            item_id,
            time.perf_counter() - started,
        )


def write_submission(path: Path, rows: list[tuple[str, str]]) -> None:
    """Записать id,answer в UTF-8 с экранированием и переводами строк LF."""
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, quoting=csv.QUOTE_ALL, lineterminator="\n")
        writer.writerow(["id", "answer"])
        writer.writerows(rows)


@dataclass(frozen=True, slots=True)
class IndexStatus:
    """Результат проверки индекса. ready=False запрещает выдавать пустой поиск за норму."""

    ready: bool
    documents: int
    chunks: int
    stored: int
    dimension: int | None
    detail: str


def index_available_knowledge(
    retriever: Retriever,
    data_dir: Path,
    *,
    strict: bool = False,
) -> IndexStatus:
    """Проиндексировать архив платформы и проверить, что коллекция не пуста.

    Ошибка индексации не останавливает запись submission.csv, но помечает
    поиск недоступным. Дальше ответы называют техническую ошибку, а не
    отсутствие сведений в базе.
    """
    model = retriever.embedding_model or "(не задана)"
    archive = find_knowledge_base(data_dir, strict=strict)
    if archive is None:
        detail = f"архив базы знаний не найден в {data_dir}"
        logger.error("Индексация не запускалась, модель эмбеддингов %s. %s", model, detail)
        retriever.note_index_unavailable(detail)
        return IndexStatus(False, 0, 0, 0, None, detail)
    try:
        report = retriever.index_details(archive)
        stored = retriever.collection_size()
    except Exception as exc:
        detail = _safe_detail(exc)
        logger.error("Индексация не выполнена, модель эмбеддингов %s: %s", model, detail)
        retriever.note_index_unavailable(detail)
        return IndexStatus(False, 0, 0, 0, None, detail)
    if (
        report.documents <= 0
        or report.chunks <= 0
        or report.stored <= 0
        or stored <= 0
        or stored != report.stored
        or not report.dimension
    ):
        detail = (
            f"коллекция недоступна или пуста: документов {report.documents}, "
            f"фрагментов {report.chunks}, записано {report.stored}, "
            f"в коллекции {stored}, размерность {report.dimension}"
        )
        logger.error("Индекс не готов, модель эмбеддингов %s. %s", model, detail)
        retriever.note_index_unavailable(detail)
        return IndexStatus(
            False,
            report.documents,
            report.chunks,
            stored,
            report.dimension,
            detail,
        )
    detail = "индекс готов"
    logger.info(
        "Индекс готов: документов %s, фрагментов %s, в коллекции %s, размерность %s, модель эмбеддингов %s",
        report.documents,
        report.chunks,
        stored,
        report.dimension,
        model,
    )
    retriever.note_index_ready()
    return IndexStatus(True, report.documents, report.chunks, stored, report.dimension, detail)


def main() -> None:
    _configure_stdio()
    started = time.monotonic()
    settings = get_settings()
    configure_logging(settings.log_level)
    strict_data_dir = data_dir_was_set()
    questions_path = find_questions(settings.data_dir, strict=strict_data_dir)
    questions = read_questions(questions_path)
    logger.info(
        "Режим %s, вопросов: %s, параллельных работников: %s",
        settings.mode.value,
        len(questions),
        settings.max_workers,
    )
    logger.info(
        "Бюджет обращений к модели %.0f с, запас до лимита %.0f с составляет %.0f с",
        RUN_BUDGET_SECONDS,
        PLATFORM_LIMIT_SECONDS,
        PLATFORM_LIMIT_SECONDS - RUN_BUDGET_SECONDS,
    )

    logger.info(
        "Эмбеддинги: модель %s, адрес задан: %s",
        settings.embedding_model or "(не задана)",
        bool(settings.embedding_base_url),
    )
    retriever = Retriever(settings)
    consultant = Consultant(settings, retriever=retriever)
    consultant.set_run_deadline(started + RUN_BUDGET_SECONDS)
    try:
        status = index_available_knowledge(
            retriever,
            settings.data_dir,
            strict=strict_data_dir,
        )
        if not status.ready:
            logger.error("Поиск по базе недоступен: %s", status.detail)
        rows = build_rows(questions, lambda question: consultant.answer(question).answer)
    finally:
        consultant.close()

    output = Path.cwd() / "submission.csv"
    write_submission(output, rows)
    logger.info(
        "Общее время выполнения %.3f с. Записан %s, строк: %s",
        time.monotonic() - started,
        output,
        len(rows),
    )


def _safe_detail(exc: BaseException) -> str:
    """Короткий текст ошибки без ключа API и без тела ответа модели."""
    text = " ".join(f"{type(exc).__name__}: {exc}".split())
    lowered = text.lower()
    if any(marker in lowered for marker in ("bearer ", "gsk_", "api_key", "sk-")):
        return f"{type(exc).__name__}: подробности скрыты"
    if len(text) > 300:
        return text[:300]
    return text


def _configure_stdio() -> None:
    """На Windows консоль может быть не в UTF-8. Журнал не должен из-за этого падать."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            reconfigure(encoding="utf-8", errors="replace")


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, ValueError) as exc:
        print(f"Ошибка входных данных: {exc}", file=sys.stderr)
        sys.exit(1)
