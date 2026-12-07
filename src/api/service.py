"""Application service layer: owns the runtime objects and orchestrates ingest/query.

Keeping orchestration here (rather than in the FastAPI routes) makes the whole
pipeline testable without HTTP and lets the benchmark reuse the same pieces.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Sequence
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict

from agent.graph import AgentRunner, build_runner
from agent.state import AgentEvent, AgentResult
from config import Settings
from embeddings import TextEmbedder, build_embedder
from ingestion.chunker import ChunkKind, DocumentChunker
from ingestion.parser import DocumentParser, ParsedDocument, build_parser
from llm import LLMClient, LLMNotConfiguredError, Message, build_llm
from retrieval.reranker import Reranker, build_reranker
from retrieval.vector_store import VectorIndex, build_index
from telemetry import STEP_CHUNK, STEP_PARSE, STEP_UPSERT, RequestTimer, get_logger

logger = get_logger("api.service")


class IngestionError(RuntimeError):
    """Raised when a document cannot be ingested."""


class _UnavailableLLM:
    """Placeholder used when no LLM credentials exist.

    Ingestion and health checks keep working without an API key; query endpoints
    fail with a 503 instead of preventing the service from starting.
    """

    async def complete(
        self,
        messages: Sequence[Message],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        model: str | None = None,
    ) -> str:
        del messages, temperature, max_tokens, model
        msg = "OPENAI_API_KEY is not configured; set it in .env to answer queries"
        raise LLMNotConfiguredError(msg)

    async def aclose(self) -> None:
        return None


class IngestResult(BaseModel):
    """Summary of one ingested document."""

    model_config = ConfigDict(extra="forbid")

    doc_id: str
    source_file: str
    parser: str
    n_pages: int
    n_parents: int
    n_children: int
    n_tables: int
    duration_ms: float
    indexed_chunks: int


@runtime_checkable
class QueryService(Protocol):
    """Interface the HTTP layer depends on (real service or a test double)."""

    settings: Settings

    async def query(
        self, query: str, *, doc_ids: Sequence[str] | None = None
    ) -> AgentResult: ...

    def stream(
        self, query: str, *, doc_ids: Sequence[str] | None = None
    ) -> AsyncIterator[AgentEvent]: ...

    async def ingest_file(
        self, path: Path, *, doc_id: str | None = None, replace: bool = True
    ) -> IngestResult: ...

    async def health(self) -> dict[str, Any]: ...

    async def aclose(self) -> None: ...


class RagService:
    """Concrete pipeline: parser -> chunker -> hybrid index -> agent graph."""

    def __init__(
        self,
        *,
        settings: Settings,
        parser: DocumentParser,
        chunker: DocumentChunker,
        index: VectorIndex,
        embedder: TextEmbedder,
        reranker: Reranker,
        llm: LLMClient,
        runner: AgentRunner,
    ) -> None:
        self.settings = settings
        self._parser = parser
        self._chunker = chunker
        self._index = index
        self._embedder = embedder
        self._reranker = reranker
        self._llm = llm
        self._runner = runner

    @classmethod
    async def create(cls, settings: Settings) -> RagService:
        """Build every component once; raises with an actionable message on failure."""
        settings.paths.ensure()
        embedder = build_embedder(settings)
        index = build_index(settings, embedder)
        await index.ensure_collection()
        reranker = build_reranker(settings)
        try:
            llm: LLMClient = build_llm(settings)
        except LLMNotConfiguredError as exc:
            logger.warning(
                "LLM is not configured; ingestion and health remain available",
                extra={"extra_fields": {"error": str(exc)}},
            )
            llm = _UnavailableLLM()
        chunker = DocumentChunker(settings, embedder)
        parser = build_parser(settings)
        runner = build_runner(
            settings=settings, llm=llm, index=index, reranker=reranker
        )
        logger.info(
            "service ready",
            extra={
                "extra_fields": {
                    "parser": parser.name,
                    "embedder": settings.embeddings.backend,
                    "index": settings.qdrant.mode,
                    "reranker": settings.reranker.backend,
                    "llm": settings.llm.model if settings.llm_configured else "unconfigured",
                }
            },
        )
        return cls(
            settings=settings,
            parser=parser,
            chunker=chunker,
            index=index,
            embedder=embedder,
            reranker=reranker,
            llm=llm,
            runner=runner,
        )

    # ---------------------------------------------------------------- ingest
    async def ingest_file(
        self, path: Path, *, doc_id: str | None = None, replace: bool = True
    ) -> IngestResult:
        timer = RequestTimer()
        with timer.step(STEP_PARSE):
            document: ParsedDocument = await asyncio.to_thread(
                self._parser.parse, path, doc_id=doc_id
            )
        with timer.step(STEP_CHUNK):
            chunks = await self._chunker.chunk(document)

        with timer.step(STEP_UPSERT):
            if replace:
                await self._index.delete_document(document.doc_id)
            indexed = await self._index.upsert(chunks.children)

        result = IngestResult(
            doc_id=document.doc_id,
            source_file=document.source_file,
            parser=document.parser,
            n_pages=document.n_pages,
            n_parents=chunks.n_parents,
            n_children=chunks.n_children,
            n_tables=sum(
                1 for chunk in chunks.children if chunk.kind is ChunkKind.TABLE
            ),
            duration_ms=round(timer.elapsed_ms(), 3),
            indexed_chunks=indexed,
        )
        logger.info(
            "document ingested",
            extra={"extra_fields": result.model_dump()},
        )
        return result

    # ----------------------------------------------------------------- query
    async def query(
        self, query: str, *, doc_ids: Sequence[str] | None = None
    ) -> AgentResult:
        return await self._runner.run(query, doc_ids=doc_ids)

    async def stream(
        self, query: str, *, doc_ids: Sequence[str] | None = None
    ) -> AsyncIterator[AgentEvent]:
        async for event in self._runner.stream(query, doc_ids=doc_ids):
            yield event

    # ---------------------------------------------------------------- health
    async def health(self) -> dict[str, Any]:
        index_ok = False
        chunks = 0
        try:
            index_ok = await self._index.health()
            chunks = await self._index.count()
        except Exception as exc:  # health must never raise
            logger.warning("index health check failed", extra={"extra_fields": {"error": str(exc)}})
        components = {
            "index": {"status": "ok" if index_ok else "unavailable",
                      "backend": self.settings.qdrant.mode,
                      "chunks": chunks},
            "llm": {
                "status": "ok" if self.settings.llm_configured else "unconfigured",
                "model": self.settings.llm.model,
            },
            "parser": {"status": "ok", "backend": self._parser.name},
            "embeddings": {"status": "ok", "backend": self.settings.embeddings.backend},
            "reranker": {
                "status": "disabled" if not self.settings.reranker.enabled else "ok",
                "backend": self.settings.reranker.backend,
            },
        }
        healthy = index_ok and self.settings.llm_configured
        return {
            "status": "ok" if healthy else "degraded",
            "app": self.settings.app_name,
            "environment": self.settings.environment,
            "components": components,
        }

    async def aclose(self) -> None:
        for name, closable in (
            ("index", self._index),
            ("embedder", self._embedder),
            ("reranker", self._reranker),
            ("llm", self._llm),
        ):
            try:
                await closable.aclose()
            except Exception as exc:  # shutdown best effort
                logger.warning(
                    "failed to close component",
                    extra={"extra_fields": {"component": name, "error": str(exc)}},
                )


__all__ = [
    "IngestResult",
    "IngestionError",
    "QueryService",
    "RagService",
]
