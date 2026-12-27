"""FastAPI entrypoint.

Endpoints:
    GET  /health   → liveness + dependency reachability
    POST /ask      → question in, grounded answer + citations out

Run from backend/:
    python -m uvicorn app.api.main:app --reload --port 8000
"""

from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from app.generation.llm_client import LLMError
from app.generation.pipeline import AskResult, ask_question

log = logging.getLogger("api")

STARTED_AT = time.monotonic()


@asynccontextmanager
async def lifespan(app: FastAPI):
    # warm the embedder once at startup instead of paying ~10s on first question
    from app.core.embeddings import get_embedder

    embedder = get_embedder()
    embedder.embed_query("warmup")
    log.info("embedder warm: %s (dim=%d)", embedder.name, embedder.dim)
    yield


app = FastAPI(
    title="Regulation Q&A Assistant",
    description="Grounded answers over RBI Master Directions with citations and refusal.",
    version="0.1.0",
    lifespan=lifespan,
)

# the React UI (week 3) runs on a different origin during development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:3000"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    top_k: int | None = Field(default=None, ge=1, le=20)


@app.get("/health")
def health() -> dict[str, object]:
    """Liveness probe; Qdrant reachability is checked cheaply."""
    from app.retrieval.search import get_qdrant

    qdrant_ok = False
    try:
        client = get_qdrant()
        client.get_collections()
        qdrant_ok = True
        client.close()
    except Exception as exc:  # noqa: BLE001 — health must never raise
        log.warning("qdrant health check failed: %s", exc)
    return {
        "status": "ok" if qdrant_ok else "degraded",
        "qdrant": qdrant_ok,
        "uptime_seconds": int(time.monotonic() - STARTED_AT),
    }


@app.post("/ask", response_model=AskResult)
def ask(request: AskRequest) -> AskResult:
    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=422, detail="question must not be blank")
    try:
        return ask_question(question, top_k=request.top_k)
    except LLMError as exc:
        # provider outage -> clear error, not a crash (plan: resilient)
        raise HTTPException(status_code=502, detail=str(exc)) from exc
