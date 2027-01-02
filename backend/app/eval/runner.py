"""Evaluation runner — CLI.

Retrieval mode (week 2 baseline; no LLM needed, free and fast):

    python -m app.eval.runner                    # all questions, top-k 10
    python -m app.eval.runner --limit 5          # smoke
    python -m app.eval.runner --tag baseline-v1  # label for the results file

Writes eval/results/retrieval_<tag>_<timestamp>.json with per-question details
+ aggregate metrics, and prints the summary table. Answer-mode (LLM judge for
faithfulness/citation accuracy) joins in week 3 behind the same CLI.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

from app.core.config import REPO_ROOT
from app.eval.gold import load_gold_set, mix_summary
from app.eval.metrics import aggregate, evaluate_question
from app.retrieval.search import retrieve

RESULTS_DIR = REPO_ROOT / "eval" / "results"

log = logging.getLogger("eval")


def run_retrieval_eval(top_k: int, limit: int, tag: str, mode: str) -> dict:
    from app.core.embeddings import get_embedder

    gold = load_gold_set()
    if limit:
        gold = gold[:limit]

    log.info("gold set: %s", mix_summary(gold))
    get_embedder()  # warm once; retrieve() reuses via the cached settings/embedder

    results = []
    for i, q in enumerate(gold, 1):
        passages = retrieve(q.question, top_k=top_k, mode=mode)
        ranked = [(p.doc_id, " > ".join(p.section_path), p.score) for p in passages]
        result = evaluate_question(q, ranked)
        results.append(result)
        status = f"rank={result.first_match_rank}" if result.answerable else "unanswerable"
        log.info("[%d/%d] %s %s", i, len(gold), q.id, status)

    metrics = aggregate(results)
    metrics["n_questions"] = len(gold)
    metrics["n_answerable"] = sum(1 for q in gold if q.answerable)
    metrics["retrieval_top_k"] = top_k

    return {
        "mode": f"retrieval_{mode}",
        "tag": tag,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "metrics": metrics,
        "per_question": [
            {
                "id": r.question_id,
                "question": r.question,
                "answerable": r.answerable,
                "first_match_rank": r.first_match_rank,
                "label_ranks": r.label_ranks,
                "retrieved": r.retrieved,
            }
            for r in results
        ],
    }


def print_summary(payload: dict) -> None:
    metrics = payload["metrics"]
    print(f"\n=== retrieval evaluation ({payload['mode']}) ===")
    for key in ("hit@5", "hit@10", "mrr", "recall@5", "recall@10"):
        if key in metrics:
            print(f"  {key:10s}: {metrics[key]:.3f}")
    print(f"  questions : {metrics['n_questions']} ({metrics['n_answerable']} answerable)")
    misses = [q for q in payload["per_question"] if q["answerable"] and q["first_match_rank"] == 0]
    if misses:
        print(f"  misses    : {', '.join(q['id'] for q in misses)}")
    print()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run retrieval evaluation against the gold set.")
    parser.add_argument("--top-k", type=int, default=10, help="passages retrieved per question")
    parser.add_argument("--limit", type=int, default=0, help="evaluate first N questions (0 = all)")
    parser.add_argument("--mode", choices=["dense", "hybrid", "rerank"], default="dense", help="retrieval mode")
    parser.add_argument("--tag", default="", help="label stored in the results filename")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    payload = run_retrieval_eval(args.top_k, args.limit, args.tag, args.mode)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    suffix = f"_{args.tag}" if args.tag else ""
    out_path = RESULTS_DIR / f"retrieval_{args.top_k}{suffix}_{stamp}.json"
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print_summary(payload)
    log.info("results written to %s", out_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
