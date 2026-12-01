"""Question answering endpoint."""

from typing import Annotated

from fastapi import APIRouter, Depends, Request
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import current_user
from app.config import Settings, get_settings
from app.db import get_session
from app.rag.answer import answer_question
from app.schemas import AskRequest, AskResponse

router = APIRouter(tags=["qa"])


@router.post("/ask", response_model=AskResponse)
async def ask(
    body: AskRequest,
    request: Request,
    session: Annotated[AsyncSession, Depends(get_session)],
    user: Annotated[str, Depends(current_user)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> AskResponse:
    """Answer only from the caller's documents, with page-level citations, or refuse."""
    result = await answer_question(
        session=session,
        llm=request.app.state.llm,
        embedder=request.app.state.embedder,
        reranker=request.app.state.reranker,
        settings=settings,
        user_id=user,
        question=body.question,
        history=[(t.role, t.content) for t in body.history],
        document_ids=body.document_ids,
    )
    return AskResponse.model_validate(result)
