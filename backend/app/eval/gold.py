"""Gold question set: load + validate.

Format (eval/gold_set.jsonl, one JSON object per line — the plan's section 9):

    id, question, question_type, expected_sources: [{doc_id, section}],
    reference_answer, answerable

`expected_sources` entries are VERIFIED against actual chunk section paths in
the processed corpus — a gold question whose expected section does not exist
as a chunk label would silently drag metrics down.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

REPO_ROOT = Path(__file__).resolve().parents[3]
GOLD_PATH = REPO_ROOT / "eval" / "gold_set.jsonl"

QUESTION_TYPES = {"direct_lookup", "multi_clause", "definition", "numerical", "out_of_scope"}


class ExpectedSource(BaseModel):
    doc_id: str
    section: str = ""  # empty = any chunk of the document counts


class GoldQuestion(BaseModel):
    id: str
    question: str
    question_type: str
    expected_sources: list[ExpectedSource] = Field(default_factory=list)
    reference_answer: str
    answerable: bool

    def is_match(self, doc_id: str, section_path: str) -> bool:
        """True if a retrieved chunk matches ANY expected source.

        Matching rule: same document AND the expected section label appears in
        the chunk's section path (case-insensitive). Empty section = document-
        level match (used sparingly — it is lenient).
        """
        if doc_id != "" and not any(exp.doc_id == doc_id for exp in self.expected_sources):
            return False
        if not self.expected_sources:
            return False
        path_lower = section_path.lower()
        return any(
            (not exp.section) or (exp.section.lower() in path_lower)
            for exp in self.expected_sources
            if exp.doc_id == doc_id
        )


def load_gold_set(path: Path = GOLD_PATH) -> list[GoldQuestion]:
    questions: list[GoldQuestion] = []
    with path.open(encoding="utf-8") as fh:
        for line_number, line in enumerate(fh, 1):
            if not line.strip():
                continue
            try:
                questions.append(GoldQuestion.model_validate_json(line))
            except Exception as exc:  # noqa: BLE001 — name the offending line
                raise ValueError(f"{path}:{line_number}: invalid gold record: {exc}") from exc

    if not questions:
        raise ValueError(f"{path}: no gold questions found")

    _validate(questions, path)
    return questions


def _validate(questions: list[GoldQuestion], path: Path) -> None:
    problems: list[str] = []
    ids = Counter(q.id for q in questions)
    for qid, count in ids.items():
        if count > 1:
            problems.append(f"duplicate id {qid} ({count}x)")
    for q in questions:
        if q.question_type not in QUESTION_TYPES:
            problems.append(f"{q.id}: unknown question_type {q.question_type!r}")
        if q.answerable and not q.expected_sources:
            problems.append(f"{q.id}: answerable=true but expected_sources is empty")
        if not q.answerable and q.expected_sources:
            problems.append(f"{q.id}: answerable=false but expected_sources is non-empty")
    if problems:
        raise ValueError(f"{path}: " + "; ".join(problems))


def mix_summary(questions: list[GoldQuestion]) -> dict[str, Any]:
    by_type = Counter(q.question_type for q in questions)
    n = len(questions)
    return {
        "total": n,
        "answerable": sum(1 for q in questions if q.answerable),
        "unanswerable": sum(1 for q in questions if not q.answerable),
        "by_type": {k: f"{v} ({100 * v / n:.0f}%)" for k, v in sorted(by_type.items())},
    }
