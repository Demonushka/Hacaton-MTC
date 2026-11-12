"""Фабрика FastAPI. Запуск из корня репозитория: uvicorn backend.main:app."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from config import get_settings
from consultant import Consultant
from dialog_history import DialogHistory
from errors import EnergytoolError, LLMError, SessionNotFoundError
from leads import LeadStore
from logging_config import configure_logging

from backend.routes import router


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    configure_logging(settings.log_level)
    history = DialogHistory(settings.sqlite_path)
    leads = LeadStore(settings.sqlite_path)
    history.init()
    leads.init()
    consultant = Consultant(settings)
    app.state.settings = settings
    app.state.history = history
    app.state.leads = leads
    app.state.consultant = consultant
    try:
        yield
    finally:
        consultant.close()


def create_app() -> FastAPI:
    app = FastAPI(title="Energytool", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://127.0.0.1:5173",
            "http://localhost:5173",
        ],
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(router)

    @app.exception_handler(SessionNotFoundError)
    async def missing_session(_: object, exc: SessionNotFoundError) -> JSONResponse:
        return JSONResponse(status_code=404, content={"detail": str(exc)})

    @app.exception_handler(LLMError)
    async def llm_failed(_: object, exc: LLMError) -> JSONResponse:
        return JSONResponse(status_code=502, content={"detail": str(exc)})

    @app.exception_handler(EnergytoolError)
    async def domain_failed(_: object, exc: EnergytoolError) -> JSONResponse:
        return JSONResponse(status_code=400, content={"detail": str(exc)})

    return app


app = create_app()
