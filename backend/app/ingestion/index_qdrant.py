"""Embed chunks and index them into Qdrant.

Week 1 ingestion, step 3 (baseline) + week 2 hybrid upgrade.

Modes:
    python -m app.ingestion.index_qdrant --limit 50        # smoke run (dense [+sparse if vocab exists])
    python -m app.ingestion.index_qdrant                   # full corpus
    python -m app.ingestion.index_qdrant --refresh         # recreate collection
    python -m app.ingestion.index_qdrant --add-sparse      # migrate existing dense index to hybrid:
                                                           #   backup dense vectors -> rebuild collection
                                                           #   with named "dense" + "bm25" spaces -> stream back
    python -m app.ingestion.index_qdrant --search "..."    # test query

Idempotency: point IDs are deterministic UUIDv5 hashes of chunk_id, so
re-runs upsert over the same points instead of duplicating.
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
from app.ingestion.sparse_bm25 import BM25Encoder, VOCAB_PATH

CHUNKS_PATH = REPO_ROOT / "data" / "processed" / "rbi_master_directions" / "chunks.jsonl"
BACKUP_PATH = REPO_ROOT / "data" / "processed" / "rbi_master_directions" / "dense_backup.jsonl"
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


def load_bm25_or_none(chunks: list[dict[str, Any]]) -> BM25Encoder | None:
    if VOCAB_PATH.exists():
        log.info("bm25 vocab found: %s", VOCAB_PATH.name)
        return BM25Encoder.load()
    log.info("building bm25 vocab over %d chunks ...", len(chunks))
    encoder = BM25Encoder.build([c["text"] for c in chunks])
    encoder.save()
    log.info("bm25 vocab: %d tokens -> %s", len(encoder.token_ids), VOCAB_PATH.name)
    return encoder


def _hybrid_collection_config(dim: int) -> models.VectorParamsDict | dict[str, Any]:
    return {
        "vectors_config": {
            "dense": models.VectorParams(size=dim, distance=models.Distance.COSINE),
        },
        "sparse_vectors_config": {
            "bm25": models.SparseVectorParams(),
        },
    }


def ensure_collection(client: QdrantClient, name: str, dim: int, refresh: bool) -> None:
    """Create the collection with named dense + bm25 sparse spaces."""
    exists = client.collection_exists(name)
    if exists and refresh:
        log.info("deleting existing collection %s (--refresh)", name)
        client.delete_collection(name)
        exists = False
    if not exists:
        log.info("creating collection %s (named dense dim=%d cosine + bm25 sparse)", name, dim)
        client.create_collection(collection_name=name, **_hybrid_collection_config(dim))


def _backup_existing_dense(client: QdrantClient, name: str) -> int:
    """Scroll all points (dense vectors + payloads) into a local backup file.

    Termination: scroll returns (points, next_offset); the last page comes back
    with next_offset=None WHILE still containing points. Breaking on empty
    points re-fetches page 1 forever (bug that produced an 83k-line backup for
    17.7k points) — break on offset=None instead.
    """
    count = 0
    offset: Any = None
    with BACKUP_PATH.open("w", encoding="utf-8") as fh:
        while True:
            points, offset = client.scroll(
                collection_name=name,
                limit=256,
                offset=offset,
                with_payload=True,
                with_vectors=True,
            )
            for point in points:
                vector = point.vector.get("dense") if isinstance(point.vector, dict) else point.vector
                fh.write(
                    json.dumps(
                        {"id": point.id, "dense": vector, "payload": point.payload},
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                count += 1
            if offset is None:
                break
    log.info("backed up %d points -> %s", count, BACKUP_PATH.name)
    return count


def add_sparse(client: QdrantClient, collection: str) -> int:
    """Migrate an existing dense-only index to hybrid (named dense + bm25).

    Never re-embeds: dense vectors are read back from Qdrant (or from the
    local backup if a previous migration was interrupted), sparse vectors are
    computed in-process from the stored chunk text.
    """
    chunks = load_chunks()
    encoder = load_bm25_or_none(chunks)
    if encoder is None:
        raise RuntimeError("unreachable: load_bm25_or_none always returns an encoder")

    expected = len(chunks)

    if not BACKUP_PATH.exists():
        if not client.collection_exists(collection):
            raise RuntimeError(f"collection {collection} missing and no backup found — run full index first")
        _backup_existing_dense(client, collection)

    # rebuild: delete old (unnamed-dense) collection, create named hybrid one
    if client.collection_exists(collection):
        client.delete_collection(collection)
    dim = get_embedder().dim
    log.info("creating hybrid collection %s (named dense dim=%d + bm25)", collection, dim)
    client.create_collection(collection_name=collection, **_hybrid_collection_config(dim))

    indexed = 0
    pending: list[models.PointStruct] = []
    started = time.time()
    with BACKUP_PATH.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            record = json.loads(line)
            text = (record.get("payload") or {}).get("text", "")
            pending.append(
                models.PointStruct(
                    id=record["id"],
                    vector={"dense": record["dense"], "bm25": encoder.encode(text)},
                    payload=record["payload"],
                )
            )
            if len(pending) >= UPSERT_BATCH:
                client.upsert(collection_name=collection, points=pending, wait=True)
                indexed += len(pending)
                pending = []
                rate = indexed / max(time.time() - started, 1e-6)
                log.info("[%d/%d] migrated (%.0f points/s)", indexed, expected, rate)
    if pending:
        client.upsert(collection_name=collection, points=pending, wait=True)
        indexed += len(pending)

    verify(client, collection, expected)
    BACKUP_PATH.unlink(missing_ok=True)  # verified -> backup no longer needed
    log.info("hybrid migration complete: %d points with dense + bm25 vectors", indexed)
    return indexed


def index_chunks(
    client: QdrantClient,
    collection: str,
    chunks: list[dict[str, Any]],
    batch_size: int,
    encoder: BM25Encoder | None,
) -> int:
    embedder = get_embedder()
    log.info("embedder: %s (dim=%d) | sparse: %s", embedder.name, embedder.dim, "bm25" if encoder else "none")

    indexed = 0
    pending: list[models.PointStruct] = []
    started = time.time()

    for start in range(0, len(chunks), batch_size):
        batch = chunks[start : start + batch_size]
        vectors = embedder.embed_documents([c["text"] for c in batch])
        for chunk, vector in zip(batch, vectors):
            vector_field: Any = {"dense": vector}
            if encoder is not None:
                vector_field["bm25"] = encoder.encode(chunk["text"])
            pending.append(
                models.PointStruct(
                    id=point_id_for(chunk["chunk_id"]),
                    vector=vector_field,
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
    from app.retrieval.search import retrieve

    passages = retrieve(query, top_k=top_k, client=client)
    print(f"\ntop {top_k} for: {query!r}\n")
    for passage in passages:
        path = " > ".join(passage.section_path) or "(no section path)"
        print(f"  score={passage.score:.3f}  {passage.doc_title[:60]}")
        print(f"    {path}")
        print(f"    {passage.text[:180]}...\n")


def main(argv: list[str] | None = None) -> int:
    # Windows consoles default to cp1252 and crash on RBI's en-dashes; force UTF-8
    for stream in (sys.stdout, sys.stderr):
        if isinstance(stream, io.TextIOWrapper) and stream.encoding.lower() not in ("utf-8", "utf8"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description="Embed chunks and index into Qdrant.")
    parser.add_argument("--limit", type=int, default=0, help="index first N chunks (0 = all)")
    parser.add_argument("--refresh", action="store_true", help="delete and recreate the collection")
    parser.add_argument("--add-sparse", action="store_true", help="migrate dense index to hybrid (no re-embedding)")
    parser.add_argument("--search", default="", help="run a test query instead of indexing")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    from app.core.config import get_settings

    settings = get_settings()
    client = QdrantClient(url=settings.qdrant_url, timeout=60)

    if args.search:
        search(client, settings.qdrant_collection, args.search)
        return 0

    if args.add_sparse:
        add_sparse(client, settings.qdrant_collection)
        return 0

    chunks = load_chunks()
    if args.limit:
        chunks = chunks[: args.limit]
        log.info("limit: %d chunks", len(chunks))

    embedder = get_embedder(settings)
    ensure_collection(client, settings.qdrant_collection, embedder.dim, args.refresh)
    encoder = load_bm25_or_none(chunks)

    indexed = index_chunks(client, settings.qdrant_collection, chunks, settings.embedding_batch_size, encoder)
    verify(client, settings.qdrant_collection, len(chunks))
    log.info("done: %d chunks indexed into %r", indexed, settings.qdrant_collection)
    return 0


if __name__ == "__main__":
    sys.exit(main())
