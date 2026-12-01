import uuid

from app.rag.retrieve import Retrieved, rrf_fuse
from app.rag.search import best_vector_score


def r(cid: uuid.UUID, **scores: float) -> Retrieved:
    return Retrieved(cid, uuid.uuid4(), "f", "p", "t", 1, 1, None, 0.0, **scores)


A, B, C = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()


def test_rrf_rewards_agreement_between_retrievers() -> None:
    vec = [r(A, vector_score=0.9), r(B, vector_score=0.8), r(C, vector_score=0.7)]
    txt = [r(C, text_score=0.5), r(B, text_score=0.4)]
    fused = rrf_fuse([vec, txt], k=60)
    # C: 1/63 + 1/61 = .032266 ; B: 2/62 = .032258 ; A: 1/61 = .016393 (one list only)
    assert [x.chunk_id for x in fused] == [C, B, A]
    assert abs(fused[1].score - 2 / 62) < 1e-12


def test_rrf_merges_per_retriever_scores() -> None:
    fused = rrf_fuse([[r(A, vector_score=0.9)], [r(A, text_score=0.3)]])
    [a] = fused
    assert a.vector_score == 0.9 and a.text_score == 0.3 and a.rrf_score == a.score


def test_rrf_handles_empty_lists() -> None:
    assert rrf_fuse([[], []]) == []
    assert [x.chunk_id for x in rrf_fuse([[r(A)], []])] == [A]


def test_best_vector_score_ignores_missing() -> None:
    assert best_vector_score([r(A), r(B, vector_score=0.4)]) == 0.4
    assert best_vector_score([]) == 0.0


def test_rerank_scores_not_double_sigmoided() -> None:
    from app.providers.rerank import to_probabilities

    assert to_probabilities([0.002, 0.97]) == [0.002, 0.97]  # already probabilities
    logits = to_probabilities([-6.0, 0.0, 4.0])
    assert logits[0] < 0.01 and logits[1] == 0.5 and logits[2] > 0.98
