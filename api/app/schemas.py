"""API request/response models."""

import uuid
from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field

from app.models import DocStatus


class DocumentOut(BaseModel):
    """Public view of a document and its ingestion status."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    filename: str
    status: DocStatus
    progress: int
    num_pages: int | None
    ocr_pages: str | None
    error: str | None
    created_at: datetime


class UploadResult(BaseModel):
    """One entry per uploaded file."""

    document: DocumentOut
    duplicate: bool


class ChatTurn(BaseModel):
    """One prior message for follow-up rewriting."""

    role: str = Field(pattern="^(user|assistant)$")
    content: str = Field(max_length=4000)


class AskRequest(BaseModel):
    """A question, optional history, optional document scope."""

    question: str = Field(min_length=1, max_length=1000)
    history: list[ChatTurn] = Field(default_factory=list, max_length=20)
    document_ids: list[uuid.UUID] | None = None


class CitationOut(BaseModel):
    """A citation chip: clicking opens `document_id` at `page` and highlights `quote`."""

    model_config = ConfigDict(from_attributes=True)

    n: int
    document_id: uuid.UUID
    filename: str
    page: int
    quote: str


class SourceOut(BaseModel):
    """A retrieved chunk shown under "Show sources"."""

    model_config = ConfigDict(from_attributes=True)

    chunk_id: uuid.UUID
    document_id: uuid.UUID
    filename: str
    page_start: int
    page_end: int
    section: str | None
    score: float
    vector_score: float | None
    text_score: float | None
    rrf_score: float | None
    rerank_score: float | None
    text: str


class AskResponse(BaseModel):
    """Answer with citations, or a refusal."""

    model_config = ConfigDict(from_attributes=True)

    answer: str
    answerable: bool
    confidence: float
    standalone_question: str
    refusal_reason: str | None
    citations: list[CitationOut]
    sources: list[SourceOut]
