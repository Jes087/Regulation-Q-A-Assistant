"""Vector retrieval over the indexed corpus.

Two modes (the ablation seam):
- dense: semantic-only — the week-1 baseline.
- hybrid: dense + BM25 sparse, fused server-side with Reciprocal Rank Fusion
  (two prefetches, Qdrant's Query API merges the ranked lists). Keyword
  matching is what regulations need ("₹300 crore", "PSLC", exact clause terms);
  dense handles paraphrase.

The mode is a parameter, so the eval runner can compare both against the same
gold set; production default comes from RETRIEVAL_MODE in settings.
"""

from __future__ import annotations

import logging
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


def retrieve(
    question: str,
    top_k: int | None = None,
    mode: str | None = None,
    client: QdrantClient | None = None,
) -> list[RetrievedPassage]:
    settings = get_settings()
    embedder = get_embedder()
    own_client = client is None
    client = client or get_qdrant()
    limit = top_k or settings.top_k
    mode = mode or settings.retrieval_mode

    try:
        if mode == "hybrid":
            from app.ingestion.sparse_bm25 import BM25Encoder, VOCAB_PATH

            if not VOCAB_PATH.exists():
                raise RuntimeError("bm25 vocab missing — run index_qdrant --add-sparse first")
            encoder = BM25Encoder.load()
            result = client.query_points(
                collection_name=settings.qdrant_collection,
                prefetch=[
                    models.Prefetch(
                        query=embedder.embed_query(question),
                        using="dense",
                        limit=settings.hybrid_prefetch_limit,
                    ),
                    models.Prefetch(
                        query=encoder.encode(question),
                        using="bm25",
                        limit=settings.hybrid_prefetch_limit,
                    ),
                ],
                query=models.FusionQuery(fusion=models.Fusion.RRF),
                limit=limit,
                with_payload=True,
            )
        else:  # dense — single-branch search, no fusion needed
            result = client.query_points(
                collection_name=settings.qdrant_collection,
                query=embedder.embed_query(question),
                using="dense",
                limit=limit,
                with_payload=True,
            )

        passages = _passages_from_points(result.points)
        log.info("retrieved %d passages [%s] for question (%d chars)", len(passages), mode, len(question))
        return passages
    finally:
        if own_client:
            client.close()
