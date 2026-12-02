"""Question answering endpoints: JSON and Server-Sent Events streaming."""

import json
import logging
from collections.abc import AsyncIterator
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Request
from fastapi.responses import StreamingResponse
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import current_user
from app.config import Settings, get_settings
from app.db import get_session
from app.providers.llm import LLMUnavailableError
from app.rag.answer import answer_question, answer_question_stream
from app.schemas import AskRequest, AskResponse, SourceOut

router = APIRouter(tags=["qa"])
log = logging.getLogger(__name__)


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


def _sse(event: str, data: Any) -> str:
    return f"event: {event}\ndata: {json.dumps(data, default=str)}\n\n"


@router.post("/ask/stream")
async def ask_stream(
    body: AskRequest,
    request: Request,
    user: Annotated[str, Depends(current_user)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> StreamingResponse:
    """Stream the answer as Server-Sent Events.

    Events: `meta` {standalone_question}, `sources` [SourceOut], `token` {text} (answer
    deltas), then `final` (AskResponse: the validated answer or a refusal, which replaces
    the streamed text) or `error` {detail}.
    """
    state = request.app.state

    async def events() -> AsyncIterator[str]:
        # Own session: request-scoped dependencies close before a stream finishes.
        async with state.sessionmaker() as session:
            try:
                async for kind, payload in answer_question_stream(
                    session=session,
                    llm=state.llm,
                    embedder=state.embedder,
                    reranker=state.reranker,
                    settings=settings,
                    user_id=user,
                    question=body.question,
                    history=[(t.role, t.content) for t in body.history],
                    document_ids=body.document_ids,
                ):
                    data: Any
                    if kind == "sources":
                        data = [SourceOut.model_validate(c).model_dump() for c in payload]
                    elif kind == "token":
                        data = {"text": payload}
                    elif kind == "final":
                        data = AskResponse.model_validate(payload).model_dump()
                    else:
                        data = payload
                    yield _sse(kind, data)
            except LLMUnavailableError:
                yield _sse("error", {"detail": "The AI model is busy. Please try again."})
            except Exception:
                log.exception("stream failed")
                yield _sse("error", {"detail": "Something went wrong answering this question."})

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
