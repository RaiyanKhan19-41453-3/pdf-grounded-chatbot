"""FastAPI service. Required contract: POST /ask."""
from __future__ import annotations

import json
import logging
import time
import uuid
from contextlib import asynccontextmanager
from contextvars import ContextVar

from fastapi import FastAPI, HTTPException
from starlette.middleware.base import BaseHTTPMiddleware

from . import config, metrics
from .cache import AnswerCache
from .schemas import AnswerResponse, Question
from .service import QAService
from .vectorstore import Store

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("pdf_chatbot")
request_id_var: ContextVar[str] = ContextVar("request_id", default="")
MAX_BODY_BYTES = 64 * 1024


def load_store() -> Store | None:
    """Load the committed index, or rebuild it from the PDF if stale/missing."""
    try:
        return Store.load(config.EMBEDDINGS, fusion=config.RETRIEVAL_FUSION)
    except Exception as exc:
        log.warning("Rebuilding index (%s)", exc)
    try:
        from .chunking import build_chunks
        from .extraction import extract_all
        return Store.build(build_chunks(extract_all()), config.EMBEDDINGS,
                           fusion=config.RETRIEVAL_FUSION)
    except Exception as exc:
        log.error("PDF/index unavailable: %s", exc)
        return None


class ObservabilityMiddleware(BaseHTTPMiddleware):
    """Request ID, latency header, body-size guard and structured log lines."""

    async def dispatch(self, request, call_next):
        request_id = str(uuid.uuid4())
        request_id_var.set(request_id)
        request.state.request_id = request_id
        started = time.perf_counter()
        if request.method in {"POST", "PUT", "PATCH"}:
            size = request.headers.get("content-length")
            if size and size.isdigit() and int(size) > MAX_BODY_BYTES:
                from fastapi import responses
                response = responses.JSONResponse(
                    status_code=413, content={"detail": "Request body too large"})
            else:
                response = await call_next(request)
        else:
            response = await call_next(request)
        elapsed_ms = (time.perf_counter() - started) * 1000
        response.headers["X-Request-ID"] = request_id
        response.headers["X-Response-Time-Ms"] = f"{elapsed_ms:.1f}"
        metrics.record(response.status_code, elapsed_ms)
        log.info(json.dumps({
            "request_id": request_id, "method": request.method,
            "path": request.url.path, "status": response.status_code,
            "latency_ms": round(elapsed_ms, 1),
        }))
        return response


def create_app(store: Store | None = None, cache: AnswerCache | None = None) -> FastAPI:
    """App factory for independent instances in tests and embedding."""
    @asynccontextmanager
    async def lifespan(instance: FastAPI):
        if instance.state.service.store is None:
            instance.state.service.store = load_store()
        ready = instance.state.service.ready
        log.info("Service %s (%d chunks)", "ready" if ready else "degraded",
                 len(instance.state.service.store.chunks) if ready else 0)
        yield

    instance = FastAPI(title="PDF Grounded Chatbot", version="2.0.0",
                       lifespan=lifespan)
    instance.add_middleware(ObservabilityMiddleware)
    instance.state.cache = cache or AnswerCache(config.CACHE_SIZE, config.CACHE_TTL_SECONDS)
    instance.state.service = QAService(store, instance.state.cache)

    @instance.get("/health")
    def health() -> dict:
        service: QAService = instance.state.service
        ready = service.ready
        return {
            "status": "ok" if ready else "degraded",
            "chunks": len(service.store.chunks) if ready else 0,
            "provider": config.LLM_PROVIDER,
            "embeddings": config.EMBEDDINGS,
            "fusion": config.RETRIEVAL_FUSION,
            "index_schema": service.store.meta.schema_version if ready and service.store.meta else None,
            **({} if ready else {"error": "PDF or index could not be read"}),
        }

    @instance.get("/health/live")
    def live() -> dict:
        return {"status": "ok"}

    @instance.get("/health/ready")
    def ready() -> dict:
        ok = instance.state.service.ready
        return {"status": "ok" if ok else "degraded"}

    @instance.get("/metrics")
    def get_metrics() -> dict:
        return metrics.snapshot(instance.state.cache.stats())

    @instance.post("/ask", response_model=AnswerResponse)
    def ask(payload: Question) -> dict:
        service: QAService = instance.state.service
        if not service.ready:
            raise HTTPException(status_code=503,
                                detail="PDF or index unavailable; please try again later")
        try:
            return service.ask(payload.question)
        except Exception as exc:
            log.exception("Answer failed: %s", exc)
            raise HTTPException(status_code=500, detail="Could not answer the question") from exc

    return instance


app = create_app()
