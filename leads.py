"""Заявки на связь со специалистом.

Регламент не требует CRM или почты: заявка хранится внутри решения.
Резюме пока собирается из реплик без языковой модели. Сжатый пересказ
подключится вместе с консультантом, отдельным полем, а не вместо диалога.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from sqlite_store import connect

_SUMMARY_LIMIT = 4000


@dataclass(frozen=True, slots=True)
class LeadRecord:
    id: int
    session_id: str
    full_name: str
    phone: str
    company: str
    summary: str
    created_at: str


class LeadStore:
    def __init__(self, path: Path) -> None:
        self._path = path

    def init(self) -> None:
        with connect(self._path) as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS leads (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL REFERENCES sessions(id),
                    full_name TEXT NOT NULL,
                    phone TEXT NOT NULL,
                    company TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )

    def create(
        self,
        *,
        session_id: str,
        full_name: str,
        phone: str,
        company: str,
        summary: str,
    ) -> LeadRecord:
        now = datetime.now(timezone.utc).isoformat()
        with connect(self._path) as connection:
            cursor = connection.execute(
                """
                INSERT INTO leads (session_id, full_name, phone, company, summary, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (session_id, full_name, phone, company, summary, now),
            )
            lead_id = int(cursor.lastrowid)
        return LeadRecord(
            id=lead_id,
            session_id=session_id,
            full_name=full_name,
            phone=phone,
            company=company,
            summary=summary,
            created_at=now,
        )

    def list_for_session(self, session_id: str) -> list[LeadRecord]:
        with connect(self._path) as connection:
            rows = connection.execute(
                """
                SELECT id, session_id, full_name, phone, company, summary, created_at
                FROM leads
                WHERE session_id = ?
                ORDER BY id
                """,
                (session_id,),
            ).fetchall()
        return [
            LeadRecord(
                id=int(row["id"]),
                session_id=row["session_id"],
                full_name=row["full_name"],
                phone=row["phone"],
                company=row["company"],
                summary=row["summary"],
                created_at=row["created_at"],
            )
            for row in rows
        ]


def build_manager_summary(turns: Sequence[tuple[str, str]]) -> str:
    """Собрать читаемый черновик резюме из реплик, без пересказа моделью."""
    lines = ["Черновик резюме (без сжатия моделью)."]
    labels = {"user": "Клиент", "assistant": "Консультант"}
    for role, content in turns:
        text = " ".join(content.split())
        if not text:
            continue
        lines.append(f"{labels.get(role, role)}: {text}")
    if len(lines) == 1:
        lines.append("В диалоге нет содержательных реплик.")
    summary = "\n".join(lines)
    if len(summary) <= _SUMMARY_LIMIT:
        return summary
    return summary[: _SUMMARY_LIMIT - 1].rstrip() + "…"
