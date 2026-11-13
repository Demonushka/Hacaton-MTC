"""Проиндексировать локальный архив базы знаний.

Скрипт не вызывает генерацию ответа и не вызывает реранкер.
Повторный запуск перезаписывает те же идентификаторы и удаляет лишние
фрагменты, поэтому дубликаты не накапливаются.

Пример:
    python scripts/index_knowledge.py
    python scripts/index_knowledge.py --questions data/demo_questions.csv --limit 10
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import data_dir_was_set, get_settings  # noqa: E402
from documents import find_knowledge_base  # noqa: E402
from errors import EnergytoolError  # noqa: E402
from retrieval import Retriever  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Индексация базы знаний Energytool")
    parser.add_argument("--questions", type=Path, help="CSV с колонками id, question")
    parser.add_argument("--limit", type=int, default=10, help="Сколько вопросов прогнать через поиск")
    args = parser.parse_args()

    settings = get_settings()
    strict = data_dir_was_set()
    archive = find_knowledge_base(settings.data_dir, strict=strict)
    if archive is None:
        if strict:
            raise SystemExit(f"Архив базы не найден в {settings.data_dir}.")
        raise SystemExit(
            "Архив базы не найден. Ожидается knowledge-base.zip в DATA_DIR или в корне проекта."
        )

    retriever = Retriever(settings)
    try:
        report = retriever.index_details(archive)
        print(f"Архив: {archive}")
        print(f"Хранилище: {settings.vector_store}")
        print(f"Модель эмбеддингов: {settings.embedding_model}")
        print(f"Документов: {report.documents}")
        print(f"Фрагментов: {report.chunks}")
        print(f"Размерность: {report.dimension}")
        print(f"Новых эмбеддингов: {report.embedded}")
        print(f"Переиспользовано: {report.reused}")
        print(f"В индексе после записи: {report.stored}")
        if args.questions is not None:
            _search(retriever, args.questions, max(1, args.limit))
    except EnergytoolError as exc:
        raise SystemExit(str(exc)) from exc
    finally:
        retriever.close()


def _search(retriever: Retriever, path: Path, limit: int) -> None:
    if not path.is_file():
        raise SystemExit(f"Файл вопросов не найден: {path}")
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows or "question" not in rows[0]:
        raise SystemExit("В CSV нет колонки question")
    print(f"Поиск по {min(limit, len(rows))} вопросам из {path}")
    for row in rows[:limit]:
        question = (row.get("question") or "").strip()
        print(f"\n[{row.get('id', '')}] {question}")
        hits = retriever.retrieve(question)
        if not hits:
            print("  ничего не найдено")
            continue
        for hit in hits:
            place = hit.headings or hit.title or hit.category
            score = "" if hit.score is None else f"{hit.score:.4f}"
            print(f"  {score}  {hit.document}  {place}")


if __name__ == "__main__":
    main()
