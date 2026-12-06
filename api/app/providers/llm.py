"""LLM providers behind one small interface."""

import asyncio
import logging
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Protocol

from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from app.config import Settings

log = logging.getLogger(__name__)


class LLMUnavailableError(RuntimeError):
    """Every configured model failed with a transient error."""


def is_transient(exc: BaseException) -> bool:
    """Retry rate limits, server errors and network failures; not 4xx client errors."""
    code = getattr(exc, "code", None)
    if not isinstance(code, int):
        code = getattr(exc, "status_code", None)  # openai SDK
    if isinstance(code, int):
        return code == 429 or code >= 500
    return not isinstance(exc, ValueError)


@dataclass
class LLMResult:
    """Raw model text plus token usage for cost tracking."""

    text: str
    input_tokens: int = 0
    output_tokens: int = 0


class LLM(Protocol):
    """Minimal text-in/text-out interface; JSON mode returns a JSON string."""

    model: str

    async def complete(
        self, system: str, prompt: str, *, json_schema: dict[str, object] | None = None
    ) -> LLMResult:
        """Generate a completion (JSON when `json_schema` is given)."""
        ...

    def stream(
        self, system: str, prompt: str, *, json_schema: dict[str, object] | None = None
    ) -> AsyncIterator[str | LLMResult]:
        """Yield text deltas, then one final LLMResult (full text + token usage)."""
        ...


class GeminiLLM:
    """Google Gemini via the google-genai SDK, temperature 0."""

    def __init__(self, api_key: str, model: str, fallback_models: list[str] | None = None) -> None:
        from google import genai

        self._client = genai.Client(api_key=api_key)
        self.model = model
        self.models = [model, *(fallback_models or [])]
        self.last_model_used = model

    async def complete(
        self, system: str, prompt: str, *, json_schema: dict[str, object] | None = None
    ) -> LLMResult:
        """Try the primary model, then each fallback, on transient (overload) errors."""
        last: BaseException | None = None
        for m in self.models:
            try:
                res = await self._complete_one(m, system, prompt, json_schema)
                self.last_model_used = m
                return res
            except Exception as exc:
                if not is_transient(exc):
                    raise
                log.warning("model %s unavailable, trying fallback: %s", m, exc)
                last = exc
        raise LLMUnavailableError("All configured LLMs are unavailable") from last

    async def stream(
        self, system: str, prompt: str, *, json_schema: dict[str, object] | None = None
    ) -> AsyncIterator[str | LLMResult]:
        """Gemini is an optional provider: emit the whole reply as one delta."""
        res = await self.complete(system, prompt, json_schema=json_schema)
        yield res.text
        yield res

    @retry(
        wait=wait_exponential(min=1, max=20),
        stop=stop_after_attempt(3),
        retry=retry_if_exception(is_transient),
        reraise=True,
    )
    async def _complete_one(
        self, model: str, system: str, prompt: str, json_schema: dict[str, object] | None
    ) -> LLMResult:
        from google.genai import types

        config = types.GenerateContentConfig(
            system_instruction=system,
            temperature=0.0,
            response_mime_type="application/json" if json_schema else "text/plain",
            response_json_schema=json_schema,
        )
        resp = await self._client.aio.models.generate_content(
            model=model, contents=prompt, config=config
        )
        usage = resp.usage_metadata
        return LLMResult(
            text=resp.text or "",
            input_tokens=(usage.prompt_token_count or 0) if usage else 0,
            output_tokens=(usage.candidates_token_count or 0) if usage else 0,
        )


class OpenAICompatLLM:
    """Any OpenAI-compatible chat API (OpenAI, DeepSeek, local servers), temperature 0."""

    def __init__(self, api_key: str, model: str, base_url: str | None = None) -> None:
        from openai import AsyncOpenAI

        self._client = AsyncOpenAI(api_key=api_key, base_url=base_url, max_retries=0)
        self.model = model

    @retry(
        wait=wait_exponential(min=1, max=20),
        stop=stop_after_attempt(3),
        retry=retry_if_exception(is_transient),
        reraise=True,
    )
    async def complete(
        self, system: str, prompt: str, *, json_schema: dict[str, object] | None = None
    ) -> LLMResult:
        # json_object mode is the portable subset; the schema goes in the prompt.
        system = _with_schema(system, json_schema)
        resp = await self._client.chat.completions.create(
            model=self.model,
            temperature=0.0,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": prompt}],
            response_format={"type": "json_object"} if json_schema else {"type": "text"},
        )
        u = resp.usage
        return LLMResult(
            text=resp.choices[0].message.content or "",
            input_tokens=u.prompt_tokens if u else 0,
            output_tokens=u.completion_tokens if u else 0,
        )

    def stream(
        self, system: str, prompt: str, *, json_schema: dict[str, object] | None = None
    ) -> AsyncIterator[str | LLMResult]:
        return _openai_stream(self._client, self.model, system, prompt, json_schema)


def _with_schema(system: str, json_schema: dict[str, object] | None) -> str:
    import json

    if not json_schema:
        return system
    return (
        f"{system}\n\nReply with a single JSON object matching this JSON schema "
        f"(keep the property order):\n{json.dumps(json_schema)}"
    )


async def _openai_stream(
    client: Any, model: str, system: str, prompt: str, json_schema: dict[str, object] | None
) -> AsyncIterator[str | LLMResult]:
    stream = await client.chat.completions.create(
        model=model,
        temperature=0.0,
        stream=True,
        stream_options={"include_usage": True},
        messages=[
            {"role": "system", "content": _with_schema(system, json_schema)},
            {"role": "user", "content": prompt},
        ],
        response_format={"type": "json_object"} if json_schema else {"type": "text"},
    )
    parts: list[str] = []
    tin = tout = 0
    async for ev in stream:
        if ev.usage:
            tin, tout = ev.usage.prompt_tokens, ev.usage.completion_tokens
        for ch in ev.choices or []:
            delta = ch.delta.content if ch.delta else None
            if delta:
                parts.append(delta)
                yield delta
    yield LLMResult("".join(parts), tin, tout)


class CodexCliLLM:
    """Generate through the host's ChatGPT login via Codex CLI."""

    model = "codex-cli"

    async def complete(
        self, system: str, prompt: str, *, json_schema: dict[str, object] | None = None
    ) -> LLMResult:
        instructions = _with_schema(system, json_schema)
        with TemporaryDirectory(prefix="policylens-") as directory:
            result_path = Path(directory) / "answer.txt"
            try:
                process = await asyncio.create_subprocess_exec(
                    "codex",
                    "exec",
                    "--ignore-user-config",
                    "--ephemeral",
                    "--skip-git-repo-check",
                    "--sandbox",
                    "read-only",
                    "--disable",
                    "shell_tool",
                    "--disable",
                    "unified_exec",
                    "-c",
                    'approval_policy="never"',
                    "-c",
                    'web_search="disabled"',
                    "-c",
                    "project_doc_max_bytes=0",
                    "-o",
                    str(result_path),
                    "-",
                    cwd=directory,
                    stdin=asyncio.subprocess.PIPE,
                    stdout=asyncio.subprocess.DEVNULL,
                    stderr=asyncio.subprocess.DEVNULL,
                )
            except OSError as exc:
                raise LLMUnavailableError("Could not start Codex CLI") from exc
            try:
                await asyncio.wait_for(
                    process.communicate(f"{instructions}\n\n{prompt}".encode()), timeout=90
                )
            except (TimeoutError, asyncio.CancelledError) as exc:
                if process.returncode is None:
                    try:
                        process.kill()
                    except ProcessLookupError:
                        pass
                    await process.wait()
                if isinstance(exc, asyncio.CancelledError):
                    raise
                raise LLMUnavailableError("Codex CLI timed out") from exc
            if process.returncode != 0 or not result_path.is_file():
                raise LLMUnavailableError("Codex CLI returned no answer")
            answer = result_path.read_text(encoding="utf-8").strip()
            if not answer:
                raise LLMUnavailableError("Codex CLI returned an empty answer")
            return LLMResult(answer)

    async def stream(
        self, system: str, prompt: str, *, json_schema: dict[str, object] | None = None
    ) -> AsyncIterator[str | LLMResult]:
        # The CLI returns a complete reply. Let the caller validate it before display.
        yield await self.complete(system, prompt, json_schema=json_schema)


class FakeLLM:
    """Scriptable LLM for tests: `responder(system, prompt, is_json) -> text`."""

    def __init__(self, responder: Callable[[str, str, bool], str] | None = None) -> None:
        self.model = "fake"
        self.calls: list[tuple[str, str]] = []
        self._responder = responder or (lambda s, p, j: '{"answerable": false}' if j else p)

    async def complete(
        self, system: str, prompt: str, *, json_schema: dict[str, object] | None = None
    ) -> LLMResult:
        self.calls.append((system, prompt))
        return LLMResult(self._responder(system, prompt, json_schema is not None), 10, 5)

    async def stream(
        self, system: str, prompt: str, *, json_schema: dict[str, object] | None = None
    ) -> AsyncIterator[str | LLMResult]:
        res = await self.complete(system, prompt, json_schema=json_schema)
        for i in range(0, len(res.text), 7):
            yield res.text[i : i + 7]
        yield res


def get_llm(settings: Settings) -> LLM:
    """Build the LLM chosen by LLM_PROVIDER."""
    if settings.llm_provider == "codex":
        return CodexCliLLM()
    if settings.llm_provider == "gemini":
        if not settings.gemini_api_key:
            raise RuntimeError("GEMINI_API_KEY is required when LLM_PROVIDER=gemini")
        return GeminiLLM(settings.gemini_api_key, settings.llm_model, settings.llm_fallback_models)
    if settings.llm_provider == "openai":
        if not settings.openai_api_key:
            raise RuntimeError("OPENAI_API_KEY is required when LLM_PROVIDER=openai")
        return OpenAICompatLLM(
            settings.openai_api_key, settings.llm_model, settings.openai_base_url
        )
    if settings.llm_provider == "fake":
        return FakeLLM()
    raise ValueError(f"Unknown LLM_PROVIDER: {settings.llm_provider}")
