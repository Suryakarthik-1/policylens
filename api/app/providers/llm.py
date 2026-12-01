"""LLM providers behind one small interface (Gemini by default, fake for tests)."""

import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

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
        if json_schema:
            # json_object mode is the portable subset; the schema goes in the prompt.
            import json

            system = f"{system}\n\nReply with a single JSON object matching this JSON schema:\n{json.dumps(json_schema)}"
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


def get_llm(settings: Settings) -> LLM:
    """Build the LLM chosen by LLM_PROVIDER."""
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
