"""LLM-as-judge with fixed rubrics, temperature 0, strict JSON."""

import json

from pydantic import BaseModel, Field

from app.providers.llm import LLM

CORRECTNESS_SYSTEM = """You grade an AI answer against a reference answer for a question about \
an insurance policy. Rubric:
- 1.0: contains every key fact of the reference (numbers, limits, conditions); extra correct \
detail is fine.
- 0.5: partially correct: some key facts right, others missing or vague, nothing contradicting.
- 0.0: wrong, contradicts the reference, or refuses when the reference has an answer.
Ignore citation markers like [1]. Reply JSON: {"score": 0|0.5|1, "reason": "..."}"""

FAITHFULNESS_SYSTEM = """You check whether an AI answer is grounded in the source passages it was \
given. Each passage is labelled with the policy document (file) it comes from, so naming that \
policy or insurer counts as supported. Split the answer into factual claims. A claim is supported \
only if the passages state it or it follows by simple arithmetic from them. Reply JSON: {"supported": <int>, "total": <int>, \
"unsupported_claims": ["..."]}. If the answer makes no factual claims, total is 0."""


class Correctness(BaseModel):
    score: float = Field(ge=0, le=1)
    reason: str = ""


class Faithfulness(BaseModel):
    supported: int = Field(ge=0)
    total: int = Field(ge=0)
    unsupported_claims: list[str] = Field(default_factory=list)

    @property
    def ratio(self) -> float:
        return 1.0 if self.total == 0 else min(1.0, self.supported / self.total)


async def _ask(llm: LLM, system: str, prompt: str, model: type[BaseModel]) -> BaseModel:
    schema = model.model_json_schema()
    for _ in range(2):
        res = await llm.complete(system, prompt, json_schema=schema)
        try:
            return model.model_validate_json(res.text)
        except Exception:
            continue
    return model.model_validate(json.loads(res.text))


async def judge_correctness(llm: LLM, question: str, reference: str, answer: str) -> Correctness:
    p = f"Question: {question}\n\nReference answer: {reference}\n\nAI answer: {answer}"
    return await _ask(llm, CORRECTNESS_SYSTEM, p, Correctness)  # type: ignore[return-value]


async def judge_faithfulness(llm: LLM, answer: str, sources: list[tuple[str, str]]) -> Faithfulness:
    """`sources` are (filename, passage text) pairs: the chunks the answer cited."""
    src = "\n\n".join(f"[{i}] (file: {f})\n{t}" for i, (f, t) in enumerate(sources, 1))
    p = f"Sources:\n{src}\n\nAI answer: {answer}"
    return await _ask(llm, FAITHFULNESS_SYSTEM, p, Faithfulness)  # type: ignore[return-value]
