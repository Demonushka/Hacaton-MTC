"""Маршруты прототипа. Ответ консультанта считается тем же классом, что и в solution.py."""

from __future__ import annotations

import sqlite3
import time

from fastapi import APIRouter, Request

from consultant import ConsultationResult
from dialog import Turn, format_transcript
from dialog_history import DialogHistory, MessageRecord
from errors import SessionNotFoundError
from leads import LeadStore, build_manager_summary
from retrieval import RetrievedChunk

from backend.schemas import (
    ChatRequest,
    ChatResponse,
    DebugInfo,
    HealthResponse,
    LeadRequest,
    LeadResponse,
    MessageInfo,
    SessionCreated,
    SessionDetail,
    SessionSummary,
    SourceInfo,
)

router = APIRouter()


@router.get("/api/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    settings = request.app.state.settings
    return HealthResponse(
        status="ok",
        mode=settings.mode.value,
        llm_configured=settings.llm_configured,
        vector_store=settings.vector_store,
    )


@router.get("/", response_model=dict[str, str])
def root() -> dict[str, str]:
    return {
        "service": "energytool",
        "health": "/api/health",
        "frontend": "http://127.0.0.1:5173",
    }


@router.post("/api/sessions", response_model=SessionCreated)
def create_session(request: Request) -> SessionCreated:
    history: DialogHistory = request.app.state.history
    session = history.create_session()
    return SessionCreated(id=session.id, created_at=session.created_at)


@router.get("/api/sessions", response_model=list[SessionSummary])
def list_sessions(request: Request) -> list[SessionSummary]:
    history: DialogHistory = request.app.state.history
    return [
        SessionSummary(
            id=session.id,
            created_at=session.created_at,
            updated_at=session.updated_at,
            preview=session.preview,
            message_count=session.message_count,
        )
        for session in history.list_sessions()
    ]


@router.get("/api/sessions/{session_id}", response_model=SessionDetail)
def get_session(session_id: str, request: Request) -> SessionDetail:
    history: DialogHistory = request.app.state.history
    messages = history.get_messages(session_id)
    return SessionDetail(id=session_id, messages=[_message_info(message) for message in messages])


@router.post("/api/chat", response_model=ChatResponse)
def chat(body: ChatRequest, request: Request) -> ChatResponse:
    history: DialogHistory = request.app.state.history
    session_id = body.session_id
    if session_id is None:
        session_id = history.create_session().id
    else:
        # Проверяем сессию до записи, чтобы не создать сообщение в пустоту.
        history.get_messages(session_id)

    history.add_message(session_id, "user", body.message)
    transcript = format_transcript(_turns(history.get_messages(session_id)))

    started = time.perf_counter()
    result: ConsultationResult = request.app.state.consultant.answer(transcript)
    elapsed_ms = int((time.perf_counter() - started) * 1000)

    history.add_message(session_id, "assistant", result.answer, result.sources)
    debug = None
    if body.debug:
        debug = DebugInfo(
            latency_ms=elapsed_ms,
            sources=[_source_info(source) for source in result.sources],
        )
    return ChatResponse(session_id=session_id, answer=result.answer, debug=debug)


@router.post("/api/leads", response_model=LeadResponse)
def create_lead(body: LeadRequest, request: Request) -> LeadResponse:
    history: DialogHistory = request.app.state.history
    leads: LeadStore = request.app.state.leads
    messages = history.get_messages(body.session_id)
    summary = build_manager_summary([(message.role, message.content) for message in messages])
    try:
        lead = leads.create(
            session_id=body.session_id,
            full_name=body.full_name,
            phone=body.phone,
            company=body.company,
            summary=summary,
        )
    except sqlite3.IntegrityError as exc:
        raise SessionNotFoundError("Сессия диалога не найдена") from exc
    return LeadResponse(
        id=lead.id,
        session_id=lead.session_id,
        full_name=lead.full_name,
        phone=lead.phone,
        company=lead.company,
        summary=lead.summary,
        created_at=lead.created_at,
    )


def _turns(messages: list[MessageRecord]) -> list[Turn]:
    turns: list[Turn] = []
    for message in messages:
        if message.role == "user":
            turns.append(Turn("user", message.content))
        elif message.role == "assistant":
            turns.append(Turn("assistant", message.content))
    return turns


def _message_info(message: MessageRecord) -> MessageInfo:
    return MessageInfo(
        id=message.id,
        role=message.role,
        content=message.content,
        sources=[_source_info(source) for source in message.sources],
    )


def _source_info(source: RetrievedChunk) -> SourceInfo:
    return SourceInfo(document=source.document, snippet=source.snippet, score=source.score)
