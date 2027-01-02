"""Vector retrieval over the indexed corpus — the ablation seam.

Three modes:
- dense:   semantic-only (week-1 baseline).
- hybrid:  dense + BM25 sparse, fused server-side with Reciprocal Rank Fusion.
- rerank:  hybrid candidates (~50) rescored by a cross-encoder that reads
           question + chunk together, then top-k. The precision stage.

The mode is a parameter, so the eval runner can compare all of them against
the same gold set; production default comes from RETRIEVAL_MODE in settings.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass

from qdrant_client import QdrantClient, models

from app.core.config import get_settings
from app.core.embeddings import get_embedder

log = logging.getLogger("retrieval")


@dataclass
class RetrievedPassage:
    """One search hit, carrying everything a citation needs."""

    chunk_id: str
    score: float
    text: str
    doc_title: str
    section_path: list[str]
    source_url: str
    doc_id: str
    updated_as_on: str | None


def get_qdrant() -> QdrantClient:
    settings = get_settings()
    return QdrantClient(url=settings.qdrant_url, timeout=30)


def _passages_from_points(points: Any) -> list[RetrievedPassage]:
    passages = []
    for hit in points:
        payload = hit.payload or {}
        passages.append(
            RetrievedPassage(
                chunk_id=str(payload.get("chunk_id", "")),
                score=float(hit.score),
                text=str(payload.get("text", "")),
                doc_title=str(payload.get("doc_title", "")),
                section_path=list(payload.get("section_path") or []),
                source_url=str(payload.get("source_url", "")),
                doc_id=str(payload.get("doc_id", "")),
                updated_as_on=payload.get("updated_as_on"),
            )
        )
    return passages


def _dense_query(client: QdrantClient, question: str, limit: int) -> Any:
    settings = get_settings()
    return client.query_points(
        collection_name=settings.qdrant_collection,
        query=get_embedder().embed_query(question),
        using="dense",
        limit=limit,
        with_payload=True,
    )


def _hybrid_query(client: QdrantClient, question: str, limit: int, candidate_limit: int) -> Any:
    settings = get_settings()
    from app.ingestion.sparse_bm25 import BM25Encoder, VOCAB_PATH

    if not VOCAB_PATH.exists():
        raise RuntimeError("bm25 vocab missing — run index_qdrant --add-sparse first")
    encoder = BM25Encoder.load()
    return client.query_points(
        collection_name=settings.qdrant_collection,
        prefetch=[
            models.Prefetch(
                query=get_embedder().embed_query(question),
                using="dense",
                limit=candidate_limit,
            ),
            models.Prefetch(
                query=encoder.encode(question),
                using="bm25",
                limit=candidate_limit,
            ),
        ],
        query=models.FusionQuery(fusion=models.Fusion.RRF),
        limit=limit,
        with_payload=True,
    )


def retrieve(
    question: str,
    top_k: int | None = None,
    mode: str | None = None,
    client: QdrantClient | None = None,
) -> list[RetrievedPassage]:
    settings = get_settings()
    own_client = client is None
    client = client or get_qdrant()
    limit = top_k or settings.top_k
    mode = mode or settings.retrieval_mode

    try:
        if mode == "dense":
            result = _dense_query(client, question, limit)
            passages = _passages_from_points(result.points)

        elif mode == "hybrid":
            result = _hybrid_query(client, question, limit, settings.hybrid_prefetch_limit)
            passages = _passages_from_points(result.points)

        elif mode == "rerank":
            # funnel stage 1: hybrid fetches a wider candidate pool
            result = _hybrid_query(client, question, settings.rerank_candidates, settings.hybrid_prefetch_limit)
            candidates = _passages_from_points(result.points)
            # funnel stage 2: cross-encoder reads question+chunk together
            from app.retrieval.reranker import get_reranker

            started = time.monotonic()
            reranked = get_reranker().rerank(question, candidates)
            rerank_seconds = time.monotonic() - started
            passages = reranked[:limit]
            log.info(
                "reranked %d candidates in %.1fs -> top %d",
                len(candidates), rerank_seconds, len(passages),
            )

        else:
            raise ValueError(f"unknown retrieval mode {mode!r}")

        log.info("retrieved %d passages [%s] for question (%d chars)", len(passages), mode, len(question))
        return passages
    finally:
        if own_client:
            client.close()
