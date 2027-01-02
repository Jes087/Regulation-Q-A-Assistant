"""Thin embedding interface — the model can be swapped without touching
indexing or retrieval code (the plan's "swap only with a reason" rule).

Contract:

- ``embed_documents(texts)`` — vectors for INDEXING the corpus.
- ``embed_query(text)`` — ONE vector for SEARCHING.

Why the split matters: BGE-family models (bge-*-en-v1.5) were trained with the
instruction "Represent this sentence for searching relevant passages:"
prepended to QUERIES ONLY. Embedding documents with the prefix — or forgetting
it on queries — measurably degrades retrieval. That per-model detail lives
inside the implementation, never in the callers.
"""

import os

# thread-pool caps MUST be set before torch/numpy load — OpenBLAS allocates
# per-thread buffers, which is what OOMs low-RAM machines. Values come from
# settings at import time of config (cheap import, no heavy deps).
from functools import lru_cache

from app.core.config import get_settings as _get_settings_for_threads

_threads = _get_settings_for_threads().embedding_threads
if _threads > 0:
    os.environ.setdefault("OMP_NUM_THREADS", str(_threads))
    os.environ.setdefault("OPENBLAS_NUM_THREADS", str(_threads))
    torch_threads = _threads  # also applied at runtime below

from abc import ABC, abstractmethod

import torch
from sentence_transformers import SentenceTransformer

from app.core.config import Settings, get_settings

_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "
_BGE_MODELS = ("BAAI/bge-small-en-v1.5", "BAAI/bge-base-en-v1.5", "BAAI/bge-large-en-v1.5")


class BaseEmbedder(ABC):
    """Interface every embedding backend must satisfy."""

    name: str
    dim: int

    @abstractmethod
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed corpus texts for indexing. Order of input == order of output."""

    @abstractmethod
    def embed_query(self, text: str) -> list[float]:
        """Embed one search query."""


class LocalEmbedder(BaseEmbedder):
    """sentence-transformers model running locally (CPU/GPU) — zero API cost,
    fully reproducible offline."""

    def __init__(self, model_name: str, device: str = "cpu", batch_size: int = 64):
        self.name = model_name
        self._batch_size = batch_size
        if _threads > 0:
            torch.set_num_threads(_threads)
        self._model = SentenceTransformer(model_name, device=device)
        # renamed across sentence-transformers versions; support both
        get_dim = getattr(self._model, "get_embedding_dimension", None) or getattr(
            self._model, "get_sentence_embedding_dimension"
        )
        self.dim = get_dim()
        self._query_prefix = _QUERY_INSTRUCTION if model_name in _BGE_MODELS else ""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors = self._model.encode(
            texts,
            batch_size=self._batch_size,
            normalize_embeddings=True,  # cosine-ready
            show_progress_bar=False,
        )
        return vectors.tolist()

    def embed_query(self, text: str) -> list[float]:
        vector = self._model.encode(
            (self._query_prefix + text).strip(),
            normalize_embeddings=True,
        )
        return vector.tolist()


@lru_cache
def _cached_embedder(model_name: str, device: str, batch_size: int) -> LocalEmbedder:
    """Model load is expensive (~10 s, hundreds of MB) — one instance per
    (model, device, batch) triple for the whole process."""
    return LocalEmbedder(model_name, device=device, batch_size=batch_size)


def get_embedder(settings: Settings | None = None) -> BaseEmbedder:
    """Factory. Week 1 ships the local embedder; an API-backed implementation
    (e.g. Gemini embeddings) slots in here later, selected from settings —
    which then also enables the "two embedding models compared" ablation."""
    settings = settings or get_settings()
    return _cached_embedder(settings.embedding_model, settings.embedding_device, settings.embedding_batch_size)
