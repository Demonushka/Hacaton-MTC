"""Схемы HTTP API. Они не используются скриптом автоматической проверки."""

from __future__ import annotations

from pydantic import BaseModel, Field, field_validator


class HealthResponse(BaseModel):
    status: str
    mode: str
    llm_configured: bool
    vector_store: str


class SessionCreated(BaseModel):
    id: str
    created_at: str


class SessionSummary(BaseModel):
    id: str
    created_at: str
    updated_at: str
    preview: str
    message_count: int


class SourceInfo(BaseModel):
    document: str
    snippet: str
    score: float | None = None


class MessageInfo(BaseModel):
    id: int
    role: str
    content: str
    sources: list[SourceInfo]


class SessionDetail(BaseModel):
    id: str
    messages: list[MessageInfo]


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=8000)
    session_id: str | None = None
    debug: bool = False

    @field_validator("message")
    @classmethod
    def strip_message(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Пустое сообщение")
        return cleaned


class DebugInfo(BaseModel):
    latency_ms: int
    sources: list[SourceInfo]


class ChatResponse(BaseModel):
    session_id: str
    answer: str
    debug: DebugInfo | None = None


class LeadRequest(BaseModel):
    session_id: str = Field(min_length=1)
    full_name: str = Field(min_length=1, max_length=200)
    phone: str = Field(min_length=1, max_length=40)
    company: str = Field(min_length=1, max_length=200)

    @field_validator("full_name", "phone", "company")
    @classmethod
    def strip_contact(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Пустое значение")
        return cleaned


class LeadResponse(BaseModel):
    id: int
    session_id: str
    full_name: str
    phone: str
    company: str
    summary: str
    created_at: str
