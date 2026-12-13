"""Stateless, private PolicyLens reader for a single InsuranceOrg bond."""

import os
import re
import secrets
from collections import Counter
from typing import Literal

import pymupdf
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile

from app.rag.citations import normalise

MAX_PDF_BYTES = 10 * 1024 * 1024
MAX_PAGES = 50
app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
STOP = set(
    "a an are about and can could do does for from had has have how i if in is it its me my of on or "
    "our policy please tell that the this to what when where which who will with would you your".split()
)


class Citation(BaseModel):
    page: int
    quote: str


class Answer(BaseModel):
    answerable: bool
    citations: list[Citation]


def terms(text: str) -> set[str]:
    return {word for word in re.findall(r"[^\W_]+", normalise(text)) if word not in STOP}


def find_quotes(data: bytes, question: str) -> Answer:
    query = terms(question)
    candidates: list[tuple[Citation, set[str]]] = []
    try:
        with pymupdf.open(stream=data, filetype="pdf") as pdf:  # type: ignore[no-untyped-call]
            if pdf.needs_pass or not 1 <= len(pdf) <= MAX_PAGES:
                raise HTTPException(422, "Use an unencrypted policy bond with at most 50 pages")
            for number, page in enumerate(pdf, 1):
                for block in page.get_text("blocks", sort=True):
                    if block[6] != 0:
                        continue
                    text = " ".join(block[4].split())
                    phrases = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", text)
                    # A PDF block can group a complete line of policy wording with nearby
                    # unrelated labels. Prefer the shorter complete quote where both match.
                    phrases.extend(
                        " ".join(line.split())
                        for line in block[4].splitlines()
                        if line.rstrip().endswith((".", "!", "?"))
                    )
                    for sentence in dict.fromkeys(phrases):
                        if 12 <= len(sentence) <= 1200 and (matched := terms(sentence) & query):
                            candidates.append((Citation(page=number, quote=sentence), matched))
    except (pymupdf.FileDataError, ValueError) as exc:
        raise HTTPException(422, "The selected bond could not be read") from exc
    found = Counter(term for _, matched in candidates for term in matched)
    if not found:
        return Answer(answerable=False, citations=[])
    # Prefer passages covering the question's distinct terms and rarer matches.
    ranked = sorted(
        candidates,
        key=lambda item: (len(item[1]), sum(1 / found[t] for t in item[1]), -len(item[0].quote)),
        reverse=True,
    )
    best, coverage = ranked[0]
    if len(coverage) < min(len(query), max(2, (len(query) + 1) // 2)):
        return Answer(answerable=False, citations=[])
    return Answer(answerable=True, citations=[best])


@app.get("/healthz")
def healthz() -> dict[str, Literal["ok"]]:
    return {"status": "ok"}


@app.post("/policy/ask", response_model=Answer)
async def ask(request: Request) -> Answer:
    token = os.environ.get("POLICYLENS_BRIDGE_TOKEN", "")
    if len(token) < 32:
        raise HTTPException(503, "Private reader is not configured")
    actual = request.headers.get("authorization", "")
    if not secrets.compare_digest(actual.encode(), f"Bearer {token}".encode()):
        raise HTTPException(401, "Service authentication required")
    length = request.headers.get("content-length", "")
    if not length.isascii() or not length.isdecimal() or request.headers.get("transfer-encoding"):
        raise HTTPException(411, "A fixed Content-Length is required")
    if len(length) > 10 or int(length) > MAX_PDF_BYTES + 65536:
        raise HTTPException(413, "Policy bond exceeds the request limit")
    async with request.form(max_files=1, max_fields=1, max_part_size=8192) as form:
        question, bond = form.get("question"), form.get("bond")
        if (
            not isinstance(question, str)
            or not 1 <= len(question.strip()) <= 1000
            or not isinstance(bond, UploadFile)
        ):
            raise HTTPException(422, "A question and one PDF bond are required")
        data = await bond.read(MAX_PDF_BYTES + 1)
        if len(data) > MAX_PDF_BYTES:
            raise HTTPException(413, "Policy bond exceeds 10 MB")
        if not data.startswith(b"%PDF-"):
            raise HTTPException(422, "The selected bond is not a PDF")
        return await run_in_threadpool(find_quotes, data, question.strip())
