"""Общее подключение SQLite для истории диалогов и заявок."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def connect(path: Path) -> Iterator[sqlite3.Connection]:
    """Открыть базу, отдать соединение и закрыть его после блока.

    Контекстный менеджер самого sqlite3 фиксирует транзакцию, но соединение
    не закрывает. Здесь закрытие явное, чтобы запросы FastAPI не копились.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    try:
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()
