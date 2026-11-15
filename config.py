"""Настройки приложения.

Два режима читают одни и те же переменные, но по-разному заполняют пропуски:

- development — локальная Ollama, Qdrant и SQLite;
- submission — только то, что передала платформа. Локальные адреса
  по умолчанию в этом режиме не подставляются.

Явные переменные окружения всегда важнее значений по умолчанию.
Файл .env не перезаписывает уже заданное окружение и не читается,
если процесс уже запущен с APP_ENV=submission.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from enum import StrEnum
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

logger = logging.getLogger(__name__)

# Имя из материалов кейса. Платформа обычно передаёт его в EMB_MODEL.
# Если переменная пуста, это запасной вариант для того же прокси, а не локальная Ollama.
PLATFORM_EMBEDDING_MODEL = "BAAI/bge-m3"


class AppMode(StrEnum):
    DEVELOPMENT = "development"
    SUBMISSION = "submission"


@dataclass(frozen=True, slots=True)
class Settings:
    """Снимок настроек. После создания не меняется."""

    mode: AppMode
    data_dir: Path
    sqlite_path: Path
    llm_base_url: str
    llm_api_key: str
    embedding_base_url: str
    embedder_api_key: str
    reranker_base_url: str
    reranker_api_key: str
    llm_model: str
    embedding_model: str
    reranker_model: str
    temperature: float
    max_tokens: int
    max_workers: int
    top_k: int
    reranker_top_n: int
    chunker: str
    request_timeout_seconds: float
    vector_store: str
    qdrant_url: str
    qdrant_collection: str
    log_level: str
    hybrid_search_enabled: bool = False

    @property
    def llm_configured(self) -> bool:
        """Генерация возможна только при адресе, модели и ключе одновременно."""
        return bool(self.llm_base_url and self.llm_model and self.llm_api_key)


def load_settings(*, dotenv: bool | None = None) -> Settings:
    """Собрать настройки из окружения.

    dotenv=False нужен тестам, чтобы не подхватить локальный .env.
    """
    mode_before_file = _explicit_mode(os.getenv("APP_ENV", ""))
    should_load_file = dotenv if dotenv is not None else mode_before_file is not AppMode.SUBMISSION
    if should_load_file:
        # override=False: переменные платформы и оболочки не затираются файлом.
        load_dotenv(override=False)

    mode = _detect_mode()
    development = mode is AppMode.DEVELOPMENT

    llm_base_url = _env("LLM_BASE_URL", "OPENAI_BASE_URL", "BASE_URL")
    llm_model = _env("LLM_MODEL", "GEN_MODEL", "OPENAI_MODEL")
    llm_api_key = _env("LLM_API_KEY", "OPENAI_API_KEY")
    embedding_base_url = _env("EMBEDDING_BASE_URL")
    embedder_api_key = _env("EMBEDDER_API_KEY", "EMBEDDING_API_KEY")
    reranker_base_url = _env("RERANKER_BASE_URL")
    vector_store = _env("VECTOR_STORE")

    if development:
        # Ключ «ollama» не секрет: локальный сервер его не проверяет,
        # а клиенту OpenAI-совместимого API заголовок нужен.
        # Адрес генерации не копируется в эмбеддинги: облачная модель
        # не должна уводить BGE-M3 с локальной Ollama.
        llm_base_url = llm_base_url or "http://127.0.0.1:11434/v1"
        llm_model = llm_model or "qwen3:4b"
        llm_api_key = llm_api_key or "ollama"
        embedding_base_url = embedding_base_url or "http://127.0.0.1:11434/v1"
        embedder_api_key = embedder_api_key or "ollama"
        vector_store = vector_store or "qdrant"
        embedding_model = _env("EMB_MODEL", default="bge-m3")
    else:
        # Платформа отдаёт один прокси. Отдельный адрес эмбеддингов
        # и реранкера используется, только если его передали явно.
        vector_store = vector_store or "local"
        embedding_model = _submission_embedding_model()
        embedding_base_url = embedding_base_url or llm_base_url
        reranker_base_url = reranker_base_url or llm_base_url

    if vector_store not in {"local", "qdrant"}:
        logger.warning(
            "Неизвестное VECTOR_STORE=%s, используется local",
            vector_store,
        )
        vector_store = "local"

    return Settings(
        mode=mode,
        data_dir=Path(_env("DATA_DIR", default="data")),
        sqlite_path=Path(_env("SQLITE_PATH", default="data/energytool.db")),
        llm_base_url=llm_base_url.rstrip("/"),
        llm_api_key=llm_api_key,
        embedding_base_url=embedding_base_url.rstrip("/"),
        embedder_api_key=embedder_api_key,
        reranker_base_url=reranker_base_url.rstrip("/"),
        reranker_api_key=_env("RERANKER_API_KEY"),
        llm_model=llm_model,
        embedding_model=embedding_model,
        reranker_model=_env("RERANKER_MODEL"),
        temperature=_number("TEMPERATURE", 0.0, 0.0, 2.0, float),
        max_tokens=_number("MAX_TOKENS", 1024, 128, 8192, int),
        max_workers=_number("MAX_WORKERS", 4, 1, 8, int),
        top_k=_number("TOP_K", 8, 1, 30, int),
        reranker_top_n=_number("RERANKER_TOP_N", 4, 1, 30, int),
        chunker=_env("CHUNKER", default="common"),
        request_timeout_seconds=_number("REQUEST_TIMEOUT_SECONDS", 60.0, 5.0, 180.0, float),
        vector_store=vector_store,
        qdrant_url=_env("QDRANT_URL", default="http://127.0.0.1:6333").rstrip("/"),
        qdrant_collection=_env("QDRANT_COLLECTION", default="energytool"),
        log_level=_env("LOG_LEVEL", default="INFO"),
        hybrid_search_enabled=_flag("HYBRID_SEARCH_ENABLED"),
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Настройки процесса. Сбрасывайте cache_clear() в тестах после смены окружения."""
    return load_settings()


def _submission_embedding_model() -> str:
    """Взять EMB_MODEL платформы либо запасное имя BAAI/bge-m3.

    Запасное имя нужно только когда переменная пуста. Явное значение
    платформы не заменяется. Ключ API здесь не читается и не пишется в журнал.
    """
    configured = _env("EMB_MODEL")
    if configured:
        return configured
    logger.warning(
        "EMB_MODEL не задан. Для эмбеддингов используется %s на прокси платформы",
        PLATFORM_EMBEDDING_MODEL,
    )
    return PLATFORM_EMBEDDING_MODEL


def data_dir_was_set() -> bool:
    """True, только если окружение передало непустое значение DATA_DIR.

    Буквальное имя переменной считается незаданным, как и у остальных настроек.
    """
    return bool(_env("DATA_DIR"))


def _detect_mode() -> AppMode:
    explicit = _explicit_mode(os.getenv("APP_ENV", ""))
    if explicit is not None:
        return explicit
    # Платформа задаёт адрес модели и не обязана задавать APP_ENV.
    # Если адрес уже есть, локальные значения подставлять нельзя.
    if _env("LLM_BASE_URL", "OPENAI_BASE_URL", "BASE_URL"):
        return AppMode.SUBMISSION
    return AppMode.DEVELOPMENT


def _explicit_mode(raw: str) -> AppMode | None:
    normalized = raw.strip().lower()
    if normalized in {"development", "dev", "local"}:
        return AppMode.DEVELOPMENT
    if normalized in {"submission", "platform"}:
        return AppMode.SUBMISSION
    return None


def _flag(name: str) -> bool:
    """Истина только для явного включающего значения. По умолчанию флаг выключен."""
    return _env(name).lower() in {"1", "true", "yes", "on"}


def _env(*names: str, default: str = "") -> str:
    """Вернуть первую непустую переменную.

    Платформа иногда передаёт буквальное имя переменной вместо значения.
    Такое значение считаем пустым, как в учебном примере сабмита.
    """
    for name in names:
        value = os.getenv(name)
        if value is None:
            continue
        stripped = value.strip()
        if stripped and stripped != name:
            return stripped
    return default


def _number(
    name: str,
    default: float,
    lower: float,
    upper: float,
    kind: type[int] | type[float],
) -> int | float:
    raw = os.getenv(name, "").strip()
    if not raw or raw == name:
        return kind(default)
    try:
        value = float(raw)
    except ValueError:
        logger.warning("Некорректное значение %s=%s, используется %s", name, raw, default)
        return kind(default)
    if value < lower or value > upper:
        clamped = min(max(value, lower), upper)
        logger.warning("Значение %s=%s вне диапазона, используется %s", name, raw, clamped)
        value = clamped
    return kind(value)
