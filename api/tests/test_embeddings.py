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
