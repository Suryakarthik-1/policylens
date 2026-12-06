"""Exercise the CLI adapter without a ChatGPT login."""

from pathlib import Path

import pytest

from app.config import Settings
from app.providers import llm


async def test_codex_stream_emits_only_the_final_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Process:
        returncode = 0

        async def communicate(self, prompt: bytes) -> None:
            assert b"Reply with a single JSON object" in prompt
            assert prompt.endswith(b"Room-rent question")
            output.write_text('{"answerable": false}', encoding="utf-8")

    async def launch(*args: str, cwd: str, **kwargs: object) -> Process:
        nonlocal output
        assert args[:2] == ("codex", "exec")
        assert "--ephemeral" in args
        assert "read-only" in args
        assert "Room-rent question" not in args
        output = Path(args[args.index("-o") + 1])
        assert output.parent == Path(cwd)
        return Process()

    output: Path
    monkeypatch.setattr(llm.asyncio, "create_subprocess_exec", launch)
    provider = llm.get_llm(Settings(llm_provider="codex", openai_api_key=""))
    parts = [
        part
        async for part in provider.stream(
            "Use the policy only", "Room-rent question", json_schema={"type": "object"}
        )
    ]
    assert parts == [llm.LLMResult('{"answerable": false}')]
    assert not output.exists()


async def test_missing_codex_cli_is_reported_as_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def launch(*args: str, **kwargs: object) -> None:
        raise FileNotFoundError("codex")

    monkeypatch.setattr(llm.asyncio, "create_subprocess_exec", launch)
    with pytest.raises(llm.LLMUnavailableError, match="Could not start Codex CLI"):
        await llm.CodexCliLLM().complete("Use the policy only", "Room-rent question")
