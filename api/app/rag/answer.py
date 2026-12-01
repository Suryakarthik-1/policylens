"""The question-answering pipeline: rewrite -> retrieve -> generate -> validate -> refuse."""

import json
import logging
import uuid
from dataclasses import dataclass, field

from pydantic import BaseModel, Field, ValidationError
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import Settings
from app.providers.embeddings import Embedder
from app.providers.llm import LLM
from app.providers.rerank import Reranker
from app.rag import prompts
from app.rag.citations import locate_page, quote_in_text
from app.rag.retrieve import Retrieved
from app.rag.search import best_vector_score, retrieve

log = logging.getLogger(__name__)

REFUSAL = "I couldn't find this in your documents."


class LLMCitation(BaseModel):
    """Citation as produced by the model (source number + verbatim quote)."""

    source: int = Field(ge=1)
    quote: str = Field(min_length=1)


class LLMAnswer(BaseModel):
    """Structured output contract for the answering call."""

    answer: str
    citations: list[LLMCitation] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0)
    answerable: bool


@dataclass
class Citation:
    """A validated citation resolved to a document page."""

    n: int
    document_id: uuid.UUID
    filename: str
    page: int
    quote: str


@dataclass
class AnswerResult:
    """Everything the API returns (and later, what we log)."""

    question: str
    standalone_question: str
    answer: str
    answerable: bool
    confidence: float
    citations: list[Citation]
    sources: list[Retrieved]
    refusal_reason: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    dropped_citations: int = 0
    extra: dict[str, object] = field(default_factory=dict)


async def rewrite_question(llm: LLM, question: str, history: list[tuple[str, str]]) -> str:
    """Make follow-ups standalone using the chat history (no-op without history)."""
    if not history:
        return question
    res = await llm.complete(prompts.REWRITE_SYSTEM, prompts.rewrite_prompt(question, history))
    return res.text.strip() or question


async def generate_answer(
    llm: LLM, question: str, chunks: list[Retrieved]
) -> tuple[LLMAnswer, int, int]:
    """Call the LLM for structured output; retry once if it fails validation."""
    schema = LLMAnswer.model_json_schema()
    prompt = prompts.answer_prompt(question, chunks)
    tin = tout = 0
    last_err: Exception | None = None
    for attempt in range(2):
        p = (
            prompt
            if attempt == 0
            else (
                f"{prompt}\n\nYour previous reply was invalid ({last_err}). "
                "Reply with JSON matching the schema only."
            )
        )
        res = await llm.complete(prompts.ANSWER_SYSTEM, p, json_schema=schema)
        tin += res.input_tokens
        tout += res.output_tokens
        try:
            return LLMAnswer.model_validate_json(res.text), tin, tout
        except (ValidationError, json.JSONDecodeError) as e:
            last_err = e
            log.warning("answer validation failed (attempt %d): %s", attempt + 1, e)
    raise ValueError(f"LLM returned invalid structured output twice: {last_err}")


def validate_citations(raw: LLMAnswer, chunks: list[Retrieved]) -> tuple[list[Citation], int]:
    """Keep citations whose source exists and whose quote is really in that source."""
    good: list[Citation] = []
    dropped = 0
    for c in raw.citations:
        if c.source > len(chunks) or not quote_in_text(c.quote, chunks[c.source - 1].text):
            dropped += 1
            continue
        ch = chunks[c.source - 1]
        page = locate_page(ch.storage_path, c.quote, ch.page_start, ch.page_end)
        good.append(Citation(c.source, ch.document_id, ch.filename, page, c.quote))
    return good, dropped


async def answer_question(
    *,
    session: AsyncSession,
    llm: LLM,
    embedder: Embedder,
    settings: Settings,
    user_id: str,
    reranker: Reranker | None = None,
    mode: str | None = None,
    question: str,
    history: list[tuple[str, str]] | None = None,
    document_ids: list[uuid.UUID] | None = None,
) -> AnswerResult:
    """Answer from the user's documents with citations, or refuse."""
    standalone = await rewrite_question(llm, question, history or [])
    chunks = await retrieve(
        session=session,
        embedder=embedder,
        reranker=reranker,
        settings=settings,
        user_id=user_id,
        query=standalone,
        document_ids=document_ids,
        mode=mode,
    )

    def refuse(reason: str, **kw: object) -> AnswerResult:
        return AnswerResult(
            question,
            standalone,
            REFUSAL,
            False,
            0.0,
            [],
            chunks,
            refusal_reason=reason,
            **kw,  # type: ignore[arg-type]
        )

    if not chunks:
        return refuse("no_documents")
    if best_vector_score(chunks) < settings.min_retrieval_score:
        return refuse("low_retrieval_score")

    raw, tin, tout = await generate_answer(llm, standalone, chunks)
    if not raw.answerable:
        return refuse("model_unanswerable", input_tokens=tin, output_tokens=tout)

    citations, dropped = validate_citations(raw, chunks)
    if not citations:
        return refuse(
            "no_valid_citations", input_tokens=tin, output_tokens=tout, dropped_citations=dropped
        )

    return AnswerResult(
        question=question,
        standalone_question=standalone,
        answer=raw.answer,
        answerable=True,
        confidence=raw.confidence,
        citations=citations,
        sources=chunks,
        input_tokens=tin,
        output_tokens=tout,
        dropped_citations=dropped,
    )
