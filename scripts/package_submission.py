"""Собрать ZIP для автоматической проверки.

Платформа требует файлы в корне архива, без внешней папки и без вложенных
пакетов. Скрипт кладёт туда только модули, которые нужны solution.py,
и requirements.txt. База знаний, .env, история и фронтенд в архив не входят:
платформа передаёт вопросы и базу сама.
"""

from __future__ import annotations

import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Порядок фиксирован, чтобы архив не менялся из-за обхода каталога.
SUBMISSION_FILES = (
    "solution.py",
    "config.py",
    "consultant.py",
    "dialog.py",
    "documents.py",
    "errors.py",
    "llm_client.py",
    "logging_config.py",
    "prompts.py",
    "retrieval.py",
    "vector_store.py",
    "requirements.txt",
)


def build_zip(destination: Path, root: Path = ROOT) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(destination, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name in SUBMISSION_FILES:
            path = root / name
            if not path.is_file():
                raise FileNotFoundError(path)
            if "/" in name or "\\" in name:
                raise ValueError(f"В сабмите запрещены вложенные пути: {name}")
            archive.write(path, arcname=name)
    return destination


def main() -> None:
    destination = build_zip(ROOT / "dist" / "submission.zip")
    print(f"Собран {destination}")


if __name__ == "__main__":
    main()
