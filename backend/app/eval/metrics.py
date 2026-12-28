"""Retrieval metrics — the plan's section 9 set: hit rate@k, MRR, recall@k.

All metrics consume the same ranked retrieval result list, so one run per
question feeds every metric.

- hit@k: fraction of questions with at least one expected source in the top k.
- MRR: mean of 1/rank of the first matching passage.
- recall@k: mean, per question, of the fraction of its expected sources found
  within the top k (matters for multi-source questions like gold-017).

Unanswerable (out-of-scope) questions are excluded here — they have no expected
source to hit. Their quality is refusal accuracy, measured in the answer pass.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from app.eval.gold import GoldQuestion


@dataclass
class QuestionResult:
    question_id: str
    question: str
    answerable: bool
    retrieved: list[dict[str, object]]
    label_ranks: dict[str, int] = field(default_factory=dict)  # expected label -> first rank (0 = missing)

    @property
    def first_match_rank(self) -> int:
        ranks = [r for r in self.label_ranks.values() if r > 0]
        return min(ranks) if ranks else 0

    @property
    def reciprocal_rank(self) -> float:
        return 1.0 / self.first_match_rank if self.first_match_rank else 0.0

    @property
    def n_expected(self) -> int:
        return len(self.label_ranks)


def evaluate_question(gold: GoldQuestion, ranked_passages: list[tuple[str, str, float]]) -> QuestionResult:
    """Score one question against a ranked retrieval result.

    ranked_passages: list of (doc_id, section_path_joined, score), best first.
    """
    label_ranks: dict[str, int] = {
        f"{e.doc_id}|{e.section or '(doc)'}": 0 for e in gold.expected_sources
    }

    for rank, (doc_id, section_path, _score) in enumerate(ranked_passages, start=1):
        path_lower = section_path.lower()
        for label, first_rank in label_ranks.items():
            if first_rank:  # already found at a better rank
                continue
            expected_doc, expected_section = label.split("|", 1)
            if doc_id != expected_doc:
                continue
            if not expected_section or expected_section == "(doc)" or expected_section.lower() in path_lower:
                label_ranks[label] = rank

    return QuestionResult(
        question_id=gold.id,
        question=gold.question,
        answerable=gold.answerable,
        retrieved=[{"doc_id": d, "section_path": s, "score": round(sc, 3)} for d, s, sc in ranked_passages],
        label_ranks=label_ranks,
    )


def aggregate(results: list[QuestionResult], k_values: tuple[int, ...] = (5, 10)) -> dict[str, float]:
    scored = [r for r in results if r.answerable]
    if not scored:
        raise ValueError("no answerable questions to score")

    metrics: dict[str, float] = {}
    for k in k_values:
        metrics[f"hit@{k}"] = sum(1 for r in scored if 0 < r.first_match_rank <= k) / len(scored)

    metrics["mrr"] = sum(r.reciprocal_rank for r in scored) / len(scored)

    for k in k_values:
        recalls = [
            sum(1 for rank in r.label_ranks.values() if 0 < rank <= k) / r.n_expected for r in scored
        ]
        metrics[f"recall@{k}"] = sum(recalls) / len(scored)

    return metrics
