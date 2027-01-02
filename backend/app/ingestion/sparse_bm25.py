"""BM25 sparse-vector encoding — implemented in-house, zero extra dependencies.

Why in-house: fastembed/Qdrant's BM25 client exists, but BM25 is simple enough
that owning ~80 lines gives full determinism and control (token ids are stable
vocab positions; IDF is fit exactly once on the corpus). Regulations need exact
term matching ("₹300 crore", "PSLC", "small account") — that is what the sparse
space provides while dense handles paraphrases.

Scheme:
- tokenize: lowercase, split on non-alphanumeric (keeps digits — "50,000",
  "2025", "26" survive as terms; currency symbols split away harmlessly)
- vocabulary: sorted unique tokens across the corpus -> stable integer ids
- IDF: smooth BM25 form, idf = ln(1 + (N - df + 0.5) / (df + 0.5))
- weights: BM25 term frequency scoring with k1=1.5, b=0.75, avgdl over corpus

The vocab/IDF table is fit once (build_vocab) and persisted to
data/processed/rbi_master_directions/bm25_vocab.json; query-time encoding uses
the same table so query and document weights are comparable.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

from qdrant_client import models

REPO_ROOT = Path(__file__).resolve().parents[3]
VOCAB_PATH = REPO_ROOT / "data" / "processed" / "rbi_master_directions" / "bm25_vocab.json"

K1 = 1.5
B = 0.75

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


class BM25Encoder:
    """Fit-once, use-everywhere sparse encoder over the chunk corpus."""

    def __init__(self, token_ids: dict[str, int], idf: dict[int, float], avgdl: float):
        self.token_ids = token_ids
        self.idf = idf
        self.avgdl = max(avgdl, 1.0)

    @classmethod
    def build(cls, texts: list[str]) -> "BM25Encoder":
        """Fit vocabulary + IDF over the corpus (call once at indexing time)."""
        doc_freq: dict[str, int] = {}
        lengths: list[int] = []
        for text in texts:
            tokens = tokenize(text)
            lengths.append(len(tokens))
            for token in set(tokens):
                doc_freq[token] = doc_freq.get(token, 0) + 1

        n_docs = max(len(texts), 1)
        vocab = sorted(doc_freq)
        token_ids = {token: i for i, token in enumerate(vocab)}
        idf = {
            token_ids[token]: math.log(1 + (n_docs - df + 0.5) / (df + 0.5))
            for token, df in doc_freq.items()
        }
        avgdl = sum(lengths) / n_docs
        return cls(token_ids, idf, avgdl)

    def encode(self, text: str) -> models.SparseVector:
        tokens = tokenize(text)
        tf: dict[int, int] = {}
        for token in tokens:
            idx = self.token_ids.get(token)
            if idx is not None:
                tf[idx] = tf.get(idx, 0) + 1

        if not tf:
            return models.SparseVector(indices=[], values=[])

        dl = len(tokens)
        indices, values = [], []
        for idx in sorted(tf):
            weight = self.idf.get(idx, 0.0) * (tf[idx] * (K1 + 1)) / (
                tf[idx] + K1 * (1 - B + B * dl / self.avgdl)
            )
            if weight > 0:
                indices.append(idx)
                values.append(round(weight, 6))
        return models.SparseVector(indices=indices, values=values)

    # ---- persistence ----

    def save(self, path: Path = VOCAB_PATH) -> None:
        payload = {
            "k1": K1,
            "b": B,
            "avgdl": self.avgdl,
            "token_ids": self.token_ids,
            "idf": {str(k): v for k, v in self.idf.items()},
        }
        path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: Path = VOCAB_PATH) -> "BM25Encoder":
        payload = json.loads(path.read_text(encoding="utf-8"))
        idf = {int(k): v for k, v in payload["idf"].items()}
        return cls(payload["token_ids"], idf, payload["avgdl"])
