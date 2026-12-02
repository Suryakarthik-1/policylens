import math

from app.ingest.embed import cache_key
from app.providers.embeddings import FakeEmbedder


async def test_fake_embedder_is_deterministic_and_normalised() -> None:
    e = FakeEmbedder(dim=64)
    [a, b] = await e.embed(["room rent limit", "room rent limit"])
    assert a == b
    assert math.isclose(sum(x * x for x in a), 1.0, rel_tol=1e-9)


def test_cache_key_depends_on_model_and_text() -> None:
    assert cache_key("m1", "x") != cache_key("m2", "x")
    assert cache_key("m1", "x") == cache_key("m1", "x")
    assert cache_key("m1", "x", is_query=True) != cache_key("m1", "x")


def test_only_transient_errors_are_retried() -> None:
    from app.providers.llm import is_transient

    class FakeApiError(Exception):
        def __init__(self, code: int) -> None:
            self.code = code

    assert is_transient(FakeApiError(429)) and is_transient(FakeApiError(503))
    assert not is_transient(FakeApiError(404)) and not is_transient(FakeApiError(400))
    assert is_transient(ConnectionError()) and not is_transient(ValueError())


async def test_rate_limiter_blocks_until_window_frees(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    from app.providers import embeddings

    clock = [0.0]
    slept: list[float] = []

    async def fake_sleep(s: float) -> None:
        slept.append(s)
        clock[0] += s

    monkeypatch.setattr(embeddings.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(embeddings.asyncio, "sleep", fake_sleep)
    lim = embeddings.RateLimiter(per_minute=10)
    await lim.acquire(6)
    await lim.acquire(4)
    assert slept == []
    clock[0] = 15.0
    await lim.acquire(5)  # must wait until t=60 for the window to free
    assert len(slept) == 1 and 44 < slept[0] < 46


async def test_gemini_embedder_batches_within_token_budget(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    from app.providers import embeddings

    e = object.__new__(embeddings.GeminiEmbedder)
    e._requests = embeddings.RateLimiter(100)
    e._tokens = embeddings.RateLimiter(1000)
    batches: list[int] = []

    async def fake_embed(batch: list[str], is_query: bool) -> list[list[float]]:
        batches.append(sum(embeddings.estimate_tokens(t) for t in batch))
        return [[1.0] for _ in batch]

    async def no_wait(units: int) -> None:
        return None

    monkeypatch.setattr(e, "_embed", fake_embed)
    monkeypatch.setattr(e._requests, "acquire", no_wait)
    monkeypatch.setattr(e._tokens, "acquire", no_wait)
    out = await e.embed(["x" * 1400] * 6)  # ~401 tokens each
    assert len(out) == 6
    assert all(b <= 1000 for b in batches) and len(batches) == 3
