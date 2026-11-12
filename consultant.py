"""Оркестратор консультации.

Один и тот же класс вызывают solution.py и веб-API. Он разбирает вопрос
и спрашивает поиск. Генерация ответа пока не вызывается: этот этап
подключает только индекс и поиск, без модели и без реранкера.
"""

from __future__ import annotations

from dataclasses import dataclass

from config import Settings
from dialog import latest_user_text, parse_question
from llm_client import LLMClient
from retrieval import RetrievedChunk, Retriever

# Текст не содержит характеристик продуктов. Он нужен, чтобы автопроверка
# получила непустой ответ, пока генерация намеренно не подключена.
NOT_READY_ANSWER = (
    "Пока не могу ответить по базе знаний Energytool: "
    "подбор документов ещё не подключён, поэтому не буду предполагать "
    "характеристики или возможности продуктов. "
    "Если вопрос срочный, оставьте контакты — с вами свяжется специалист."
)


@dataclass(frozen=True, slots=True)
class ConsultationResult:
    answer: str
    sources: tuple[RetrievedChunk, ...]


class Consultant:
    def __init__(
        self,
        settings: Settings,
        retriever: Retriever | None = None,
        llm: LLMClient | None = None,
    ) -> None:
        self._settings = settings
        self._retriever = retriever if retriever is not None else Retriever(settings)
        self._llm = llm if llm is not None else LLMClient(settings)

    def close(self) -> None:
        self._retriever.close()
        self._llm.close()

    def answer(self, question: str) -> ConsultationResult:
        """Ответить на один независимый вопрос платформы или на собранный диалог.

        question может быть одиночной репликой или стенограммой с метками
        «Пользователь» и «Ассистент». Учитывается последняя реплика пользователя.
        """
        turns = parse_question(question)
        query = latest_user_text(turns)
        sources = tuple(self._retriever.retrieve(query))
        # Генерация намеренно не вызывается и при найденных фрагментах.
        return ConsultationResult(answer=NOT_READY_ANSWER, sources=sources)
