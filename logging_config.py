"""Единая настройка журнала для скрипта проверки и веб-приложения."""

from __future__ import annotations

import logging

_CONFIGURED = False


def configure_logging(level: str) -> None:
    """Настроить корневой журнал один раз за процесс.

    Повторный вызов не сбрасывает конфигурацию, которую мог задать
    хост-процесс платформы.
    """
    global _CONFIGURED
    if _CONFIGURED or logging.getLogger().handlers:
        _CONFIGURED = True
        return

    numeric_level = getattr(logging, level.upper(), logging.INFO)
    if not isinstance(numeric_level, int):
        numeric_level = logging.INFO

    logging.basicConfig(
        level=numeric_level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    _CONFIGURED = True
