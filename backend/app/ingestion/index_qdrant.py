"""Embed chunks and index them into Qdrant.

Week 1 ingestion, step 3 (baseline): dense-vector-only indexing — hybrid
(sparse/keyword) joins in week 2 as an ablation, so the collection is created
dense-only for now and re-ingestion (which is idempotent by design) rebuilds
it if hybrid needs a different collection config.

Idempotency: point IDs are deterministic UUIDv5 hashes of chunk_id, so
re-running this script upserts over the same points instead of duplicating.

Usage (from backend/):
    python -m app.ingestion.index_qdrant --limit 50        # smoke run
    python -m app.ingestion.index_qdrant                   # full corpus
    python -m app.ingestion.index_qdrant --refresh         # recreate collection first
    python -m app.ingestion.index_qdrant --search "what are the KYC rules for small accounts?"
"""

from __future__ import annotations

import argparse
import io
import json
import logging
import sys
import time
import uuid
from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient, models

from app.core.config import REPO_ROOT
from app.core.embeddings import get_embedder

CHUNKS_PATH = REPO_ROOT / "data" / "processed" / "rbi_master_directions" / "chunks.jsonl"
UPSERT_BATCH = 256  # points per upsert call

log = logging.getLogger("index_qdrant")


def load_chunks() -> list[dict[str, Any]]:
    if not CHUNKS_PATH.exists():
        raise FileNotFoundError(f"{CHUNKS_PATH} not found — run parse_chunk first")
    chunks: list[dict[str, Any]] = []
    with CHUNKS_PATH.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                chunks.append(json.loads(line))
    return chunks


def point_id_for(chunk_id: str) -> str:
    """Deterministic ID: same chunk -> same point -> idempotent upserts."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"regulation-qa/chunk/{chunk_id}"))


def ensure_collection(client: QdrantClient, name: str, dim: int, refresh: bool) -> None:
    exists = client.collection_exists(name)
    if exists and refresh:
        log.info("deleting existing collection %s (--refresh)", name)
        client.delete_collection(name)
        exists = False
    if not exists:
        log.info("creating collection %s (dim=%d, cosine)", name, dim)
        client.create_collection(
            collection_name=name,
            vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE),
        )


def index_chunks(client: QdrantClient, collection: str, chunks: list[dict[str, Any]], batch_size: int) -> int:
    embedder = get_embedder()
    log.info("embedder: %s (dim=%d)", embedder.name, embedder.dim)

    indexed = 0
    pending: list[models.PointStruct] = []
    started = time.time()

    for start in range(0, len(chunks), batch_size):
        batch = chunks[start : start + batch_size]
        vectors = embedder.embed_documents([c["text"] for c in batch])
        for chunk, vector in zip(batch, vectors):
            pending.append(
                models.PointStruct(
                    id=point_id_for(chunk["chunk_id"]),
                    vector=vector,
                    payload={**chunk},
                )
            )
        if len(pending) >= UPSERT_BATCH:
            client.upsert(collection_name=collection, points=pending, wait=True)
            indexed += len(pending)
            pending = []
            rate = indexed / max(time.time() - started, 1e-6)
            log.info("[%d/%d] indexed (%.0f chunks/s)", indexed, len(chunks), rate)

    if pending:
        client.upsert(collection_name=collection, points=pending, wait=True)
        indexed += len(pending)

    return indexed


def verify(client: QdrantClient, collection: str, expected: int) -> None:
    count = client.count(collection_name=collection, exact=True).count
    status = "OK" if count == expected else "MISMATCH"
    log.info("verify: %d points in Qdrant vs %d chunks expected -> %s", count, expected, status)


def search(client: QdrantClient, collection: str, query: str, top_k: int = 5) -> None:
    embedder = get_embedder()
    vector = embedder.embed_query(query)
    result = client.query_points(
        collection_name=collection,
        query=vector,
        limit=top_k,
        with_payload=True,
    )
    print(f"\ntop {top_k} for: {query!r}\n")
    for hit in result.points:
        payload = hit.payload or {}
        path = " > ".join(payload.get("section_path") or [])
        print(f"  score={hit.score:.3f}  {payload.get('doc_title', '')[:60]}")
        print(f"    {path}")
        print(f"    {payload.get('text', '')[:180]}...\n")


def main(argv: list[str] | None = None) -> int:
    # Windows consoles default to cp1252 and crash on RBI's en-dashes; force UTF-8
    for stream in (sys.stdout, sys.stderr):
        if isinstance(stream, io.TextIOWrapper) and stream.encoding.lower() not in ("utf-8", "utf8"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description="Embed chunks and index into Qdrant.")
    parser.add_argument("--limit", type=int, default=0, help="index first N chunks (0 = all)")
    parser.add_argument("--refresh", action="store_true", help="delete and recreate the collection")
    parser.add_argument("--search", default="", help="run a test query instead of indexing")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    from app.core.config import get_settings

    settings = get_settings()
    embedder = get_embedder(settings)
    client = QdrantClient(url=settings.qdrant_url, timeout=30)

    if args.search:
        search(client, settings.qdrant_collection, args.search)
        return 0

    ensure_collection(client, settings.qdrant_collection, embedder.dim, args.refresh)

    chunks = load_chunks()
    if args.limit:
        chunks = chunks[: args.limit]
        log.info("limit: %d chunks", len(chunks))

    indexed = index_chunks(client, settings.qdrant_collection, chunks, settings.embedding_batch_size)
    verify(client, settings.qdrant_collection, len(chunks))
    log.info("done: %d chunks indexed into %r", indexed, settings.qdrant_collection)
    return 0


if __name__ == "__main__":
    sys.exit(main())
