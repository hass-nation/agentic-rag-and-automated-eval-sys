"""FastAPI application: JSON query, SSE streaming and PDF ingestion.

The routes are deliberately thin: all orchestration lives in
:class:`api.service.RagService`, and the service is injected so tests can run
against an in-process fake without a vector database or an LLM.
"""

from __future__ import annotations

import asyncio
import json
import re
import shutil
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any

from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from agent.state import AgentEvent, AgentResult
from api.service import IngestResult, QueryService, RagService
from config import Settings, get_settings
from ingestion.chunker import ChunkingError
from ingestion.parser import ParseError
from llm import LLMNotConfiguredError
from telemetry import configure_logging, get_logger

logger = get_logger("api.main")

_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")
_UPLOAD_CHUNK = 1 << 20


class QueryRequest(BaseModel):
    """Request body for ``/query`` and ``/query/stream``."""

    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=2, max_length=2000)
    doc_ids: list[str] | None = Field(
        default=None, description="Restrict retrieval to these document ids"
    )


def create_app(
    settings: Settings | None = None, service: QueryService | None = None
) -> FastAPI:
    """Application factory; ``service`` short-circuits runtime construction."""
    resolved = settings or get_settings()
    configure_logging(
        resolved.observability.log_level, json_logs=resolved.observability.json_logs
    )
    owned_service = service is None

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if app.state.service is None:
            try:
                app.state.service = await RagService.create(app.state.settings)
                app.state.startup_error = None
            except Exception as exc:  # keep the API up; /health reports the problem
                app.state.startup_error = str(exc)
                logger.error(
                    "service failed to start",
                    extra={"extra_fields": {"error": str(exc)}},
                )
        try:
            yield
        finally:
            if app.state.owned_service and app.state.service is not None:
                await app.state.service.aclose()

    app = FastAPI(
        title="Financial Document Intelligence Agent",
        version="0.1.0",
        description=(
            "Agentic RAG over SEC filings and technical PDFs with hybrid retrieval, "
            "cross-encoder reranking, verified citations and a self-correction loop."
        ),
        lifespan=lifespan,
    )
    app.state.settings = resolved
    app.state.service = service
    app.state.startup_error = None
    app.state.owned_service = owned_service

    if resolved.api.cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=resolved.api.cors_origins,
            allow_methods=["GET", "POST"],
            allow_headers=["*"],
        )

    def require_service(request: Request) -> QueryService:
        current: QueryService | None = request.app.state.service
        if current is None:
            detail = request.app.state.startup_error or "service is not initialised"
            raise HTTPException(status_code=503, detail=f"service unavailable: {detail}")
        return current

    @app.get("/health", tags=["ops"])
    async def health(request: Request) -> dict[str, Any]:
        current: QueryService | None = request.app.state.service
        if current is None:
            return {
                "status": "degraded",
                "app": request.app.state.settings.app_name,
                "error": request.app.state.startup_error,
            }
        return await current.health()

    @app.post("/query", response_model=AgentResult, tags=["query"])
    async def query(body: QueryRequest, request: Request) -> AgentResult:
        current = require_service(request)
        if not current.settings.llm_configured:
            raise HTTPException(
                status_code=503,
                detail=(
                    "OPENAI_API_KEY is not configured; export it or add it to .env "
                    "(ingestion still works without it)"
                ),
            )
        started = time.perf_counter()
        try:
            result = await current.query(body.query.strip(), doc_ids=body.doc_ids)
        except LLMNotConfiguredError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("query failed")
            raise HTTPException(status_code=500, detail=f"query failed: {exc}") from exc
        logger.info(
            "query served",
            extra={
                "extra_fields": {
                    "status": result.status.value,
                    "citations": len(result.citations),
                    "elapsed_ms": round((time.perf_counter() - started) * 1000.0, 1),
                }
            },
        )
        return result

    async def event_stream(
        current: QueryService, query: str, doc_ids: list[str] | None
    ) -> AsyncIterator[str]:
        try:
            async for event in current.stream(query, doc_ids=doc_ids):
                yield _sse(event)
        except Exception as exc:  # streaming errors become SSE error frames
            logger.exception("stream failed")
            yield _sse(
                AgentEvent(
                    type="error",
                    message="stream failed",
                    data={"error": str(exc)[:300]},
                )
            )

    async def heartbeat_stream(
        source: AsyncIterator[str], interval_s: float
    ) -> AsyncIterator[str]:
        iterator = source.__aiter__()
        pending: asyncio.Future[str] | None = None
        try:
            while True:
                if pending is None:
                    pending = asyncio.ensure_future(anext(iterator))
                done, _ = await asyncio.wait({pending}, timeout=interval_s)
                if not done:
                    yield ": keep-alive\n\n"
                    continue
                try:
                    frame = pending.result()
                except StopAsyncIteration:
                    break
                pending = None
                yield frame
        finally:
            if pending is not None and not pending.done():
                pending.cancel()

    @app.post("/query/stream", tags=["query"])
    async def query_stream_post(body: QueryRequest, request: Request) -> StreamingResponse:
        current = require_service(request)
        return _streaming_response(
            heartbeat_stream(
                event_stream(current, body.query.strip(), body.doc_ids),
                request.app.state.settings.api.sse_heartbeat_s,
            )
        )

    @app.get("/query/stream", tags=["query"])
    async def query_stream_get(
        request: Request,
        q: Annotated[str, Query(min_length=2, max_length=2000, description="Question")],
        doc_ids: Annotated[list[str] | None, Query(description="Restrict to doc ids")] = None,
    ) -> StreamingResponse:
        current = require_service(request)
        return _streaming_response(
            heartbeat_stream(
                event_stream(current, q.strip(), doc_ids),
                request.app.state.settings.api.sse_heartbeat_s,
            )
        )

    @app.post("/ingest", response_model=IngestResult, tags=["ingestion"])
    async def ingest(
        request: Request,
        file: Annotated[UploadFile, File(description="PDF filing")],
        doc_id: Annotated[str | None, Query(max_length=120)] = None,
        replace: Annotated[
            bool, Query(description="Replace an earlier ingest of the same document")
        ] = True,
    ) -> IngestResult:
        current = require_service(request)
        settings: Settings = request.app.state.settings
        max_bytes = settings.api.max_upload_mb * 1024 * 1024
        filename = _safe_filename(file.filename or "upload.pdf")
        if not filename.lower().endswith(".pdf"):
            raise HTTPException(status_code=415, detail="only PDF files are supported")

        settings.paths.ensure()
        # Stage in a per-upload directory so the original filename (and therefore
        # the citation label) survives; the directory is removed afterwards.
        target_dir = settings.paths.upload_dir / uuid.uuid4().hex
        target_dir.mkdir(parents=True, exist_ok=True)
        target = target_dir / filename
        size = 0
        try:
            with target.open("wb") as handle:
                while chunk := await file.read(_UPLOAD_CHUNK):
                    size += len(chunk)
                    if size > max_bytes:
                        raise HTTPException(
                            status_code=413,
                            detail=f"file exceeds {settings.api.max_upload_mb} MB limit",
                        )
                    await asyncio.to_thread(handle.write, chunk)
            if size == 0:
                raise HTTPException(status_code=400, detail="uploaded file is empty")
            with target.open("rb") as handle:
                if await asyncio.to_thread(handle.read, 5) != b"%PDF-":
                    raise HTTPException(status_code=415, detail="file is not a valid PDF")
            result = await current.ingest_file(target, doc_id=doc_id, replace=replace)
        except HTTPException:
            raise
        except ParseError as exc:
            raise HTTPException(status_code=422, detail=f"parse failed: {exc}") from exc
        except ChunkingError as exc:
            raise HTTPException(status_code=422, detail=f"chunking failed: {exc}") from exc
        except Exception as exc:
            logger.exception("ingestion failed")
            raise HTTPException(status_code=500, detail=f"ingestion failed: {exc}") from exc
        finally:
            await file.close()
            shutil.rmtree(target_dir, ignore_errors=True)
        return result

    return app


def _streaming_response(source: AsyncIterator[str]) -> StreamingResponse:
    return StreamingResponse(
        source,
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


def _sse(event: AgentEvent) -> str:
    payload = json.dumps(event.model_dump(mode="json"), ensure_ascii=False)
    return f"event: {event.type}\ndata: {payload}\n\n"


def _safe_filename(name: str) -> str:
    cleaned = _SAFE_NAME_RE.sub("_", Path(name).name).strip("._") or "upload.pdf"
    return cleaned[:120]


app = create_app()


def run() -> None:
    """Console entry point (``fin-doc-intel-api``)."""
    import uvicorn

    settings = get_settings()
    uvicorn.run(
        "api.main:app",
        host=settings.api.host,
        port=settings.api.port,
        log_level=settings.observability.log_level.lower(),
    )


if __name__ == "__main__":  # pragma: no cover
    run()
