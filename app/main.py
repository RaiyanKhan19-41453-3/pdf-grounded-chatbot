"""FastAPI service. Exact required contract: POST /ask."""
from __future__ import annotations

import json
import logging
import time
import uuid

from fastapi import FastAPI, HTTPException
from starlette.middleware.base import BaseHTTPMiddleware

from . import config, metrics
from .answers import answer
from .schemas import AnswerResponse, Question
from .vectorstore import Store

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("pdf_chatbot")
app = FastAPI(title="PDF Grounded Chatbot", version="1.0.0")


class ObservabilityMiddleware(BaseHTTPMiddleware):
    """Request ID, latency header, structured log line and simple counters."""

    async def dispatch(self, request, call_next):
        request_id = str(uuid.uuid4())
        request.state.request_id = request_id
        started = time.perf_counter()
        response = await call_next(request)
        elapsed_ms = (time.perf_counter() - started) * 1000
        response.headers["X-Request-ID"] = request_id
        response.headers["X-Response-Time-Ms"] = f"{elapsed_ms:.1f}"
        metrics.record(response.status_code, elapsed_ms)
        log.info(json.dumps({
            "request_id": request_id,
            "method": request.method,
            "path": request.url.path,
            "status": response.status_code,
            "latency_ms": round(elapsed_ms, 1),
        }))
        return response


app.add_middleware(ObservabilityMiddleware)

store: Store | None = None


@app.on_event("startup")
def startup() -> None:
    global store
    try:
        store = Store.load(config.EMBEDDINGS)
        log.info("Loaded index: %d chunks", len(store.chunks))
        return
    except Exception as exc:  # index missing or stale -> rebuild from the PDF
        log.warning("Rebuilding index (%s)", exc)
    try:
        from .chunking import build_chunks
        from .extraction import extract_all
        store = Store.build(build_chunks(extract_all()), config.EMBEDDINGS)
        log.info("Built index: %d chunks", len(store.chunks))
    except Exception as exc:  # unreadable/missing PDF must not crash the server
        log.error("PDF/index unavailable: %s", exc)
        store = None


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok" if store else "degraded",
        "chunks": len(store.chunks) if store else 0,
        "provider": config.LLM_PROVIDER,
        "embeddings": config.EMBEDDINGS,
        **({} if store else {"error": "PDF or index could not be read"}),
    }


@app.get("/metrics")
def get_metrics() -> dict:
    return metrics.snapshot()


@app.post("/ask", response_model=AnswerResponse)
def ask(payload: Question) -> dict:
    if store is None:
        raise HTTPException(status_code=503,
                            detail="PDF or index unavailable; please try again later")
    try:
        return answer(payload.question, store)
    except Exception as exc:
        log.exception("Answer failed: %s", exc)
        raise HTTPException(status_code=500, detail="Could not answer the question") from exc
