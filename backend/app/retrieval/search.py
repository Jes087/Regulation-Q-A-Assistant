"""Vector retrieval over the indexed corpus.

Week-1 baseline: dense-only. Week 2 adds sparse/BM25 + fusion + reranking as
measured ablations — the call signature here is the stable seam those plug into.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from qdrant_client import QdrantClient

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


def retrieve(question: str, top_k: int | None = None, client: QdrantClient | None = None) -> list[RetrievedPassage]:
    """Embed the question and return the top-k passages, best first."""
    settings = get_settings()
    embedder = get_embedder()
    own_client = client is None
    client = client or get_qdrant()
    try:
        vector = embedder.embed_query(question)
        result = client.query_points(
            collection_name=settings.qdrant_collection,
            query=vector,
            limit=top_k or settings.top_k,
            with_payload=True,
        )
        passages = []
        for hit in result.points:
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
        log.info("retrieved %d passages for question (%d chars)", len(passages), len(question))
        return passages
    finally:
        if own_client:
            client.close()
