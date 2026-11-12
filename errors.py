"""Ошибки предметной области.

Их обрабатывают API и точка входа. Бизнес-модули не подменяют их
общими Exception, чтобы вызывающий код мог отличить сбой настроек
от сбоя модели и от отсутствующей сессии.
"""

from __future__ import annotations


class EnergytoolError(Exception):
    """Базовая ошибка приложения."""


class ConfigurationError(EnergytoolError):
    """Текущих настроек недостаточно для запрошенной операции."""


class KnowledgeBaseError(EnergytoolError):
    """Архив базы знаний недоступен или не содержит поддерживаемых файлов."""


class VectorStoreError(EnergytoolError):
    """Векторное хранилище не приняло запрос или вернуло непонятный ответ.

    unavailable=True означает, что до сервиса не удалось достучаться.
    Это не то же самое, что пустой результат поиска.
    """

    def __init__(self, message: str, *, unavailable: bool = False) -> None:
        super().__init__(message)
        self.unavailable = unavailable


class LLMError(EnergytoolError):
    """Языковая модель, эмбеддинги или реранкер не ответили пригодным результатом."""


class SessionNotFoundError(EnergytoolError):
    """Сессия диалога с указанным идентификатором не найдена."""
