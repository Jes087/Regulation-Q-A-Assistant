"""Cross-encoder reranking — the precision stage of the retrieval funnel.

Retrieval modes (dense, BM25, fused hybrid) score chunks with cheap proxies:
meaning-distance or term overlap. A cross-encoder instead reads the question
and a chunk TOGETHER as one transformer input and outputs a relevance score —
far more accurate, far too slow to run over 17,705 chunks. Hence the funnel:

    17,705 chunks ──(hybrid retrieval)──► ~50 candidates ──(rerank)──► top-k

Model choice on a 5.9 GB machine: cross-encoder/ms-marco-MiniLM-L-6-v2
(~22M params, ~90 MB). The stronger BAAI/bge-reranker-base (~1.1 GB) is a
settings change away but risks the OpenBLAS OOM failures seen on this box.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from functools import lru_cache

from sentence_transformers import CrossEncoder

from app.core.config import Settings, get_settings
from app.retrieval.search import RetrievedPassage


class BaseReranker(ABC):
    """Interface every reranking backend must satisfy."""

    name: str

    @abstractmethod
    def rerank(self, question: str, passages: list[RetrievedPassage]) -> list[RetrievedPassage]:
        """Return the passages re-sorted by relevance (best first), with
        `score` replaced by the reranker's own relevance score."""


class LocalCrossEncoderReranker(BaseReranker):
    """sentence-transformers CrossEncoder, local CPU, zero API cost."""

    def __init__(self, model_name: str, batch_size: int = 16):
        self.name = model_name
        self._batch_size = batch_size
        self._model = CrossEncoder(model_name)

    def rerank(self, question: str, passages: list[RetrievedPassage]) -> list[RetrievedPassage]:
        if not passages:
            return passages
        pairs = [(question, p.text) for p in passages]
        scores = self._model.predict(pairs, batch_size=self._batch_size)
        rescored = [
            RetrievedPassage(
                chunk_id=p.chunk_id,
                score=float(score),
                text=p.text,
                doc_title=p.doc_title,
                section_path=p.section_path,
                source_url=p.source_url,
                doc_id=p.doc_id,
                updated_as_on=p.updated_as_on,
            )
            for p, score in zip(passages, scores)
        ]
        rescored.sort(key=lambda p: p.score, reverse=True)
        return rescored


@lru_cache
def _cached_reranker(model_name: str, batch_size: int) -> LocalCrossEncoderReranker:
    """One instance per (model, batch) triple — model load is expensive."""
    return LocalCrossEncoderReranker(model_name, batch_size=batch_size)


def get_reranker(settings: Settings | None = None) -> BaseReranker:
    settings = settings or get_settings()
    return _cached_reranker(settings.rerank_model, settings.rerank_batch_size)
