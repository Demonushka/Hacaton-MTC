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
from collections.abc import Callable
from pathlib import Path

from config import get_settings
from consultant import Consultant
from logging_config import configure_logging

logger = logging.getLogger(__name__)

ANSWER_LIMIT = 10_000


def find_questions(data_dir: Path) -> Path:
    """Найти входной CSV. Платформа использует questions.csv, пример — ещё и train.csv."""
    names = ("questions.csv", "train.csv")
    roots = [data_dir, Path.cwd() / data_dir, Path.cwd()]
    seen: set[Path] = set()
    for root in roots:
        for name in names:
            candidate = (root / name).resolve()
            if candidate in seen:
                continue
            seen.add(candidate)
            if candidate.is_file():
                return candidate
    raise FileNotFoundError(
        "Не найден questions.csv. Положите его в каталог DATA_DIR "
        "(по умолчанию data/questions.csv)."
    )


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


def build_rows(
    questions: list[tuple[str, str]],
    answer_fn: Callable[[str], str],
) -> list[tuple[str, str]]:
    """Посчитать ответы, сохранив исходные id и исходный порядок."""
    return [(item_id, render_answer(answer_fn(question))) for item_id, question in questions]


def write_submission(path: Path, rows: list[tuple[str, str]]) -> None:
    """Записать id,answer в UTF-8 с экранированием и переводами строк LF."""
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, quoting=csv.QUOTE_ALL, lineterminator="\n")
        writer.writerow(["id", "answer"])
        writer.writerows(rows)


def main() -> None:
    _configure_stdio()
    settings = get_settings()
    configure_logging(settings.log_level)
    questions_path = find_questions(settings.data_dir)
    questions = read_questions(questions_path)
    logger.info(
        "Режим %s, вопросов: %s, параллельность пока не используется (MAX_WORKERS=%s)",
        settings.mode.value,
        len(questions),
        settings.max_workers,
    )

    consultant = Consultant(settings)
    try:
        rows = build_rows(questions, lambda question: consultant.answer(question).answer)
    finally:
        consultant.close()

    output = Path.cwd() / "submission.csv"
    write_submission(output, rows)
    logger.info("Записан %s, строк: %s", output, len(rows))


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
