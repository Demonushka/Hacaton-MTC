"""Разбор текста вопроса платформы на реплики.

Автопроверка передаёт либо один вопрос, либо короткую историю прямо
в поле question. Отдельного JSON истории в контракте нет. Состояние
между разными id не хранится: каждый вопрос самодостаточен.

В примерах организаторов реплики размечены так:

    Пользователь: ...
    Ассистент: ...

Строка без метки продолжает предыдущую реплику. Если меток нет,
весь текст считается одним сообщением пользователя.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

Role = Literal["user", "assistant"]

_ROLE_LINE = re.compile(r"^(Пользователь|Ассистент)\s*:\s*(.*)$")


@dataclass(frozen=True, slots=True)
class Turn:
    role: Role
    content: str


def parse_question(question: str) -> list[Turn]:
    """Преобразовать поле question в последовательность реплик."""
    lines = question.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    has_roles = any(_ROLE_LINE.match(line) for line in lines)
    if not has_roles:
        text = question.strip()
        return [Turn("user", text)] if text else []

    turns: list[Turn] = []
    leading: list[str] = []
    for line in lines:
        match = _ROLE_LINE.match(line)
        if match is None:
            if turns:
                separator = "\n" if turns[-1].content else ""
                turns[-1] = Turn(turns[-1].role, f"{turns[-1].content}{separator}{line}")
            elif line.strip():
                # Текст до первой метки не выбрасываем: он относится к первой реплике.
                leading.append(line.strip())
            continue
        role: Role = "user" if match.group(1).lower() == "пользователь" else "assistant"
        content = match.group(2).strip()
        if leading:
            content = "\n".join([*leading, content]).strip()
            leading = []
        turns.append(Turn(role, content))

    return [turn for turn in turns if turn.content.strip()]


def latest_user_text(turns: list[Turn]) -> str:
    """Текст последней реплики пользователя. Именно на неё отвечает бот."""
    for turn in reversed(turns):
        if turn.role == "user" and turn.content.strip():
            return turn.content.strip()
    return ""


def format_transcript(turns: list[Turn]) -> str:
    """Собрать реплики в тот же текстовый вид, который присылает платформа."""
    labels = {"user": "Пользователь", "assistant": "Ассистент"}
    return "\n".join(f"{labels[turn.role]}: {turn.content}" for turn in turns)
