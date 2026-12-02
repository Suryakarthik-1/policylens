"""Upload, list and status endpoints for documents."""

import hashlib
import uuid
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import current_user
from app.config import Settings, get_settings
from app.db import get_session
from app.ingest.pipeline import ingest_document
from app.models import Document
from app.schemas import DocumentOut, UploadResult

router = APIRouter(prefix="/documents", tags=["documents"])

Session = Annotated[AsyncSession, Depends(get_session)]
User = Annotated[str, Depends(current_user)]
Cfg = Annotated[Settings, Depends(get_settings)]


@router.post("", response_model=list[UploadResult], status_code=202)
async def upload(
    files: list[UploadFile],
    request: Request,
    background: BackgroundTasks,
    session: Session,
    user: User,
    settings: Cfg,
) -> list[UploadResult]:
    """Upload PDFs. Re-uploads of identical files are de-duplicated by SHA-256."""
    limit = settings.max_upload_mb * 1024 * 1024
    results: list[UploadResult] = []
    for f in files:
        data = await f.read(limit + 1)
        if len(data) > limit:
            raise HTTPException(413, f"{f.filename} exceeds {settings.max_upload_mb} MB")
        if not data.startswith(b"%PDF"):
            raise HTTPException(415, f"{f.filename} is not a PDF")
        digest = hashlib.sha256(data).hexdigest()

        existing = await session.scalar(
            select(Document).where(Document.user_id == user, Document.sha256 == digest)
        )
        if existing:
            results.append(
                UploadResult(document=DocumentOut.model_validate(existing), duplicate=True)
            )
            continue

        doc_id = uuid.uuid4()
        path = settings.storage_dir / user / f"{doc_id}.pdf"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        doc = Document(
            id=doc_id,
            user_id=user,
            filename=f.filename or "document.pdf",
            sha256=digest,
            storage_path=str(path),
        )
        session.add(doc)
        await session.commit()
        await session.refresh(doc)
        background.add_task(
            ingest_document,
            doc.id,
            request.app.state.sessionmaker,
            request.app.state.embedder,
            settings,
        )
        results.append(UploadResult(document=DocumentOut.model_validate(doc), duplicate=False))
    return results


@router.get("", response_model=list[DocumentOut])
async def list_documents(session: Session, user: User) -> list[Document]:
    """List the caller's documents, newest first."""
    rows = await session.scalars(
        select(Document).where(Document.user_id == user).order_by(Document.created_at.desc())
    )
    return list(rows)


@router.get("/{doc_id}", response_model=DocumentOut)
async def get_document(doc_id: uuid.UUID, session: Session, user: User) -> Document:
    """Ingestion status/progress for one document (poll this for the progress bar)."""
    return await _owned(doc_id, session, user)


async def _owned(doc_id: uuid.UUID, session: AsyncSession, user: str) -> Document:
    """Load a document, 404 unless it belongs to `user` (never reveal others' ids)."""
    doc = await session.get(Document, doc_id)
    if doc is None or doc.user_id != user:
        raise HTTPException(404, "Document not found")
    return doc


@router.get("/{doc_id}/file", response_class=FileResponse)
async def get_document_file(doc_id: uuid.UUID, session: Session, user: User) -> FileResponse:
    """The original PDF, for the citation viewer."""
    doc = await _owned(doc_id, session, user)
    path = Path(doc.storage_path)
    if not path.exists():
        raise HTTPException(404, "File missing from storage")
    return FileResponse(
        path,
        media_type="application/pdf",
        filename=doc.filename,
        content_disposition_type="inline",
    )


@router.delete("/{doc_id}", status_code=204)
async def delete_document(doc_id: uuid.UUID, session: Session, user: User) -> None:
    """Delete a document, its chunks and its stored file."""
    doc = await _owned(doc_id, session, user)
    Path(doc.storage_path).unlink(missing_ok=True)
    await session.delete(doc)
    await session.commit()
