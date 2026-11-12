"""История диалогов в SQLite.

Автопроверка сессии не сохраняет: каждый вопрос там независим.
История нужна веб-прототипу. «Новый диалог» создаёт другую сессию
и не удаляет прежнюю: регламент требует оставить все сессии для проверки,
включая разговоры без заявки.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from errors import SessionNotFoundError
from retrieval import RetrievedChunk
from sqlite_store import connect


@dataclass(frozen=True, slots=True)
class SessionRecord:
    id: str
    created_at: str
    updated_at: str
    preview: str
    message_count: int


@dataclass(frozen=True, slots=True)
class MessageRecord:
    id: int
    session_id: str
    role: str
    content: str
    sources: tuple[RetrievedChunk, ...]


class DialogHistory:
    def __init__(self, path: Path) -> None:
        self._path = path

    def init(self) -> None:
        with connect(self._path) as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL REFERENCES sessions(id),
                    role TEXT NOT NULL CHECK(role IN ('user', 'assistant')),
                    content TEXT NOT NULL,
                    sources_json TEXT NOT NULL DEFAULT '[]',
                    created_at TEXT NOT NULL
                )
                """
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(session_id, id)"
            )

    def create_session(self) -> SessionRecord:
        now = _now()
        session_id = str(uuid.uuid4())
        with connect(self._path) as connection:
            connection.execute(
                "INSERT INTO sessions (id, created_at, updated_at) VALUES (?, ?, ?)",
                (session_id, now, now),
            )
        return SessionRecord(
            id=session_id,
            created_at=now,
            updated_at=now,
            preview="",
            message_count=0,
        )

    def list_sessions(self) -> list[SessionRecord]:
        with connect(self._path) as connection:
            rows = connection.execute(
                """
                SELECT
                    s.id,
                    s.created_at,
                    s.updated_at,
                    (
                        SELECT content FROM messages
                        WHERE session_id = s.id AND role = 'user'
                        ORDER BY id LIMIT 1
                    ) AS preview,
                    (SELECT COUNT(*) FROM messages WHERE session_id = s.id) AS message_count
                FROM sessions s
                ORDER BY s.updated_at DESC
                """
            ).fetchall()
        return [
            SessionRecord(
                id=row["id"],
                created_at=row["created_at"],
                updated_at=row["updated_at"],
                preview=(row["preview"] or "")[:120],
                message_count=int(row["message_count"]),
            )
            for row in rows
        ]

    def get_messages(self, session_id: str) -> list[MessageRecord]:
        self._ensure_session(session_id)
        with connect(self._path) as connection:
            rows = connection.execute(
                """
                SELECT id, session_id, role, content, sources_json
                FROM messages
                WHERE session_id = ?
                ORDER BY id
                """,
                (session_id,),
            ).fetchall()
        return [_message_from_row(row) for row in rows]

    def add_message(
        self,
        session_id: str,
        role: str,
        content: str,
        sources: tuple[RetrievedChunk, ...] = (),
    ) -> MessageRecord:
        if role not in {"user", "assistant"}:
            raise ValueError(f"Неизвестная роль сообщения: {role}")
        self._ensure_session(session_id)
        now = _now()
        payload = json.dumps(
            [
                {"document": source.document, "snippet": source.snippet, "score": source.score}
                for source in sources
            ],
            ensure_ascii=False,
        )
        with connect(self._path) as connection:
            cursor = connection.execute(
                """
                INSERT INTO messages (session_id, role, content, sources_json, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (session_id, role, content, payload, now),
            )
            connection.execute(
                "UPDATE sessions SET updated_at = ? WHERE id = ?",
                (now, session_id),
            )
            message_id = int(cursor.lastrowid)
        return MessageRecord(
            id=message_id,
            session_id=session_id,
            role=role,
            content=content,
            sources=sources,
        )

    def _ensure_session(self, session_id: str) -> None:
        with connect(self._path) as connection:
            row = connection.execute(
                "SELECT 1 FROM sessions WHERE id = ?",
                (session_id,),
            ).fetchone()
        if row is None:
            raise SessionNotFoundError("Сессия диалога не найдена")


def _message_from_row(row: sqlite3.Row) -> MessageRecord:
    sources: list[RetrievedChunk] = []
    try:
        raw_sources = json.loads(row["sources_json"] or "[]")
    except json.JSONDecodeError:
        raw_sources = []
    if isinstance(raw_sources, list):
        for item in raw_sources:
            if not isinstance(item, dict):
                continue
            score = item.get("score")
            sources.append(
                RetrievedChunk(
                    document=str(item.get("document", "")),
                    snippet=str(item.get("snippet", "")),
                    score=float(score) if isinstance(score, (int, float)) else None,
                )
            )
    return MessageRecord(
        id=int(row["id"]),
        session_id=row["session_id"],
        role=row["role"],
        content=row["content"],
        sources=tuple(sources),
    )


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()
