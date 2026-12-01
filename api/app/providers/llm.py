"""LLM providers behind one small interface (Gemini by default, fake for tests)."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

from tenacity import retry, retry_if_not_exception_type, stop_after_attempt, wait_exponential

from app.config import Settings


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

    def __init__(self, api_key: str, model: str) -> None:
        from google import genai

        self._client = genai.Client(api_key=api_key)
        self.model = model

    @retry(
        wait=wait_exponential(min=1, max=20),
        stop=stop_after_attempt(4),
        retry=retry_if_not_exception_type(ValueError),
        reraise=True,
    )
    async def complete(
        self, system: str, prompt: str, *, json_schema: dict[str, object] | None = None
    ) -> LLMResult:
        from google.genai import types

        config = types.GenerateContentConfig(
            system_instruction=system,
            temperature=0.0,
            response_mime_type="application/json" if json_schema else "text/plain",
            response_json_schema=json_schema,
        )
        resp = await self._client.aio.models.generate_content(
            model=self.model, contents=prompt, config=config
        )
        usage = resp.usage_metadata
        return LLMResult(
            text=resp.text or "",
            input_tokens=(usage.prompt_token_count or 0) if usage else 0,
            output_tokens=(usage.candidates_token_count or 0) if usage else 0,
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
        return GeminiLLM(settings.gemini_api_key, settings.llm_model)
    if settings.llm_provider == "fake":
        return FakeLLM()
    raise ValueError(f"Unknown LLM_PROVIDER: {settings.llm_provider}")
