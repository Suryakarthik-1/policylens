"""API request/response models."""

import uuid
from datetime import datetime

from pydantic import BaseModel, ConfigDict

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
