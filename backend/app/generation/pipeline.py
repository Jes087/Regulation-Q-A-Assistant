"""The /ask pipeline: retrieve → ground → generate → map citations → respond.

Citation mapping rule (the anti-hallucination core): the LLM returns only
source NUMBERS it used; every citation field the API exposes comes from OUR
stored payload, never from LLM output. Refusal semantics: `grounded=false`
means the LLM judged the retrieved sources insufficient — score thresholds
alone are unsafe (measured: out-of-corpus questions score ~0.78).
"""

from __future__ import annotations

import logging
import time

from pydantic import BaseModel, Field

from app.generation.llm_client import BaseLLM, LLMError, get_llm
from app.generation.prompts import SYSTEM_INSTRUCTION, build_prompt
from app.retrieval.search import RetrievedPassage, retrieve

log = logging.getLogger("pipeline")


# ---- what the LLM must return (source numbers only — no free-form metadata) ----


class LLMAnswer(BaseModel):
    answer: str = Field(description="The answer, citing sources as [number]")
    grounded: bool = Field(
        description="true if the provided sources contain the answer; false if they do not"
    )
    used_sources: list[int] = Field(
        description="Numbers of the sources actually used, e.g. [1, 3]; empty if grounded=false"
    )


# ---- what the API returns (citations mapped back to stored metadata) ----


class Citation(BaseModel):
    number: int
    chunk_id: str
    doc_title: str
    section_path: str
    score: float
    source_url: str


class AskResult(BaseModel):
    question: str
    answer: str
    grounded: bool
    citations: list[Citation]
    retrieved: list[Citation]
    latency_ms: int
    model: str


def _to_citation(number: int, passage: RetrievedPassage) -> Citation:
    return Citation(
        number=number,
        chunk_id=passage.chunk_id,
        doc_title=passage.doc_title,
        section_path=" > ".join(passage.section_path) or "(no section path)",
        score=round(passage.score, 3),
        source_url=passage.source_url,
    )


def ask_question(question: str, top_k: int | None = None, llm: BaseLLM | None = None) -> AskResult:
    started = time.monotonic()
    passages = retrieve(question, top_k=top_k)
    llm = llm or get_llm()

    if not passages:
        return AskResult(
            question=question,
            answer="No passages were retrieved for this question, so no grounded answer is possible.",
            grounded=False,
            citations=[],
            retrieved=[],
            latency_ms=int((time.monotonic() - started) * 1000),
            model=llm.name,
        )

    prompt = build_prompt(question, passages)
    llm_answer = llm.generate_structured(SYSTEM_INSTRUCTION, prompt, LLMAnswer)

    # map the LLM's source numbers back to real stored metadata
    citations: list[Citation] = []
    for number in llm_answer.used_sources:
        if 1 <= number <= len(passages):
            citations.append(_to_citation(number, passages[number - 1]))
        else:
            log.warning("LLM cited source %d which was not provided; dropped", number)

    return AskResult(
        question=question,
        answer=llm_answer.answer.strip(),
        grounded=llm_answer.grounded,
        citations=citations,
        retrieved=[_to_citation(i + 1, p) for i, p in enumerate(passages)],
        latency_ms=int((time.monotonic() - started) * 1000),
        model=llm.name,
    )
