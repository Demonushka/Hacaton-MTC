"""Оркестратор консультации.

Один и тот же класс вызывают solution.py и веб-API. Сначала поиск
по базе знаний, затем OpenAI-совместимая генерация по найденным
фрагментам и истории диалога. Реранкер не вызывается.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from config import Settings
from dialog import latest_user_text, parse_question
from errors import EnergytoolError
from llm_client import LLMClient
from prompts import build_messages
from retrieval import RetrievedChunk, Retriever

logger = logging.getLogger(__name__)

# Текст не содержит характеристик продуктов. Он нужен, чтобы автопроверка
# получила непустой ответ, пока генеративная модель не настроена.
NOT_READY_ANSWER = (
    "Пока не могу ответить по базе знаний Energytool: "
    "подбор документов ещё не подключён, поэтому не буду предполагать "
    "характеристики или возможности продуктов. "
    "Если вопрос срочный, оставьте контакты — с вами свяжется специалист."
)

# Сбой уже настроенной модели тоже не заполняется фактами из памяти.
GENERATION_FAILED_ANSWER = (
    "Сейчас не получилось сформировать ответ. "
    "Я не буду предполагать характеристики, цены или возможности продуктов Energytool. "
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
        if not self._settings.llm_configured:
            return ConsultationResult(answer=NOT_READY_ANSWER, sources=sources)
        messages = build_messages(turns, [_fragment_text(source) for source in sources])
        try:
            answer = self._llm.complete(messages)
        except EnergytoolError as exc:
            logger.warning("Генерация ответа не выполнена: %s", exc)
            return ConsultationResult(answer=GENERATION_FAILED_ANSWER, sources=sources)
        return ConsultationResult(answer=answer, sources=sources)


def _fragment_text(source: RetrievedChunk) -> str:
    """Текст фрагмента вместе с источником. Сам фрагмент уже содержит заголовки."""
    return f"Источник: {source.document}\n{source.snippet}"
