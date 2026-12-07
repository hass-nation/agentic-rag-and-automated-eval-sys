"""Shared test doubles: a scripted LLM, an in-memory index and a fake service.

No test touches a real Qdrant instance, a model download or an LLM endpoint.
"""

from __future__ import annotations

import json
import re
from collections.abc import AsyncIterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest

from agent.state import AgentEvent, AgentResult, AgentStatus
from config import Settings
from ingestion.chunker import ChunkKind
from llm import Message
from retrieval.vector_store import SearchHit

_GRADE_ID_RE = re.compile(r"CHUNK (\S+)")


def deep_merge(base: dict[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(merged.get(key), Mapping):
            merged[key] = deep_merge(dict(merged[key]), value)
        else:
            merged[key] = value
    return merged


@pytest.fixture
def make_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    """Factory for hermetic settings (no YAML, no .env, no ambient env)."""
    monkeypatch.setenv("FDI_CONFIG_FILE", str(tmp_path / "missing.yaml"))
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("FDI_API_KEY", raising=False)

    def _make(**overrides: Any) -> Settings:
        base: dict[str, Any] = {
            "environment": "test",
            "api_key": "test-key",  # FakeLLM is injected; the route only checks presence
            "embeddings": {"backend": "hash", "dimension": 64},
            "qdrant": {"mode": "memory"},
            "reranker": {"enabled": True, "backend": "lexical", "top_n": 4},
            "retrieval": {
                "top_k_dense": 4,
                "top_k_sparse": 4,
                "top_k_fused": 4,
                "top_k_final": 3,
                "expand_parent": False,
                "max_chunks_per_doc": 4,
            },
            "agent": {
                "max_retries": 2,
                "relevance_threshold": 0.6,
                "min_relevant_chunks": 2,
                "max_sub_queries": 2,
                "max_context_tokens": 400,
            },
            "chunking": {
                "parent_target_tokens": 80,
                "child_target_tokens": 40,
                "child_overlap_tokens": 8,
                "min_child_tokens": 5,
                "semantic_boundaries": False,
                "max_parent_chars": 2000,
            },
            "paths": {
                "data_dir": str(tmp_path / "data"),
                "upload_dir": str(tmp_path / "data" / "uploads"),
                "artifact_dir": str(tmp_path / "artifacts"),
                "bm25_stats_path": str(tmp_path / "artifacts" / "bm25.json"),
            },
            "llm": {
                "provider": "openai-compatible",
                "base_url": "http://127.0.0.1:9/v1",
                "model": "test-model",
                "judge_model": "test-model",
            },
            "api": {"sse_heartbeat_s": 0.2},
        }
        return Settings(_env_file=None, **deep_merge(base, overrides))

    return _make


@pytest.fixture
def settings(make_settings: Any) -> Settings:
    return make_settings()


def make_hit(
    *,
    chunk_id: str = "doc-1:c00001",
    doc_id: str = "doc-1",
    source_file: str = "10-K.pdf",
    page: int = 12,
    text: str = "Total revenue for fiscal 2023 was $5.1 billion.",
    kind: ChunkKind = ChunkKind.TEXT,
    section: str = "Consolidated Statements of Operations",
    parent_text: str | None = None,
    score: float = 0.8,
) -> SearchHit:
    return SearchHit(
        chunk_id=chunk_id,
        doc_id=doc_id,
        source_file=source_file,
        text=text,
        kind=kind,
        page_start=page,
        page_end=page,
        score=score,
        retrieval_score=score,
        section=section,
        parent_id=f"{doc_id}:p00000",
        parent_text=parent_text,
        table_markdown=text if kind is ChunkKind.TABLE else None,
    )


class FakeLLM:
    """Scripted chat client keyed on the system prompt."""

    def __init__(self) -> None:
        self.sub_queries: list[str] = []
        self.grader_batches: list[list[float]] = []
        self.rewrite_query: str = "rewritten query"
        self.answer: str = "Total revenue was $5.1 billion [10-K.pdf, 12]."
        self.calls: list[list[Message]] = []
        self.kinds: list[str] = []

    async def complete(
        self,
        messages: Sequence[Message],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        model: str | None = None,
    ) -> str:
        del temperature, max_tokens, model
        self.calls.append(list(messages))
        system = messages[0].content
        if "retrieval planner" in system:
            self.kinds.append("decompose")
            return json.dumps({"sub_queries": self.sub_queries})
        if "strict evidence grader" in system:
            self.kinds.append("grade")
            batch = self.grader_batches.pop(0) if self.grader_batches else []
            chunk_ids = _GRADE_ID_RE.findall(messages[1].content)
            grades = [
                {
                    "chunk_id": chunk_id,
                    "relevance": batch[index] if index < len(batch) else 0.0,
                    "reason": "scripted",
                }
                for index, chunk_id in enumerate(chunk_ids)
            ]
            return json.dumps({"grades": grades})
        if "rewrite failed search" in system:
            self.kinds.append("rewrite")
            return json.dumps({"query": self.rewrite_query})
        self.kinds.append("generate")
        return self.answer

    async def aclose(self) -> None:
        return None


class FakeIndex:
    """Index double returning predefined hit batches, one per retrieval call."""

    def __init__(self, batches: Sequence[Sequence[SearchHit]] | None = None) -> None:
        self.batches = [list(batch) for batch in (batches or [])]
        self.calls: list[dict[str, Any]] = []
        self.deleted: list[str] = []
        self._cursor = 0

    async def hybrid_search(
        self,
        query: str,
        *,
        top_k: int,
        doc_ids: Sequence[str] | None = None,
        use_sparse: bool = True,
    ) -> list[SearchHit]:
        self.calls.append(
            {
                "query": query,
                "top_k": top_k,
                "doc_ids": list(doc_ids or []),
                "use_sparse": use_sparse,
            }
        )
        batch = self.batches[min(self._cursor, len(self.batches) - 1)] if self.batches else []
        self._cursor += 1
        return [hit.model_copy(deep=True) for hit in batch][:top_k]

    async def ensure_collection(self, *, recreate: bool = False) -> None:
        del recreate

    async def upsert(self, chunks: Sequence[Any]) -> int:
        return len(chunks)

    async def delete_document(self, doc_id: str) -> None:
        self.deleted.append(doc_id)

    async def count(self) -> int:
        return len(self.batches[0]) if self.batches else 0

    async def health(self) -> bool:
        return True

    async def aclose(self) -> None:
        return None


class FakeService:
    """Minimal QueryService implementation for HTTP tests."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.queries: list[str] = []
        self.answer = "Total revenue was $5.1 billion [10-K.pdf, 12]."
        self.closed = False

    async def query(self, query: str, *, doc_ids: Sequence[str] | None = None) -> AgentResult:
        del doc_ids
        self.queries.append(query)
        return AgentResult(
            query=query,
            answer=self.answer,
            status=AgentStatus.OK,
            grounded=True,
            timings={"total_ms": 12.5},
        )

    async def stream(
        self, query: str, *, doc_ids: Sequence[str] | None = None
    ) -> AsyncIterator[AgentEvent]:
        del doc_ids
        self.queries.append(query)
        yield AgentEvent(type="node", node="decompose", message="starting")
        yield AgentEvent(
            type="result",
            node="verify",
            data={"query": query, "answer": self.answer, "status": "ok"},
            elapsed_ms=10.0,
        )

    async def ingest_file(
        self, path: Path, *, doc_id: str | None = None, replace: bool = True
    ) -> Any:
        del doc_id, replace
        from api.service import IngestResult

        return IngestResult(
            doc_id="doc-1",
            source_file=path.name,
            parser="fake",
            n_pages=1,
            n_parents=1,
            n_children=1,
            n_tables=0,
            duration_ms=1.0,
            indexed_chunks=1,
        )

    async def health(self) -> dict[str, Any]:
        return {"status": "ok", "components": {"index": {"status": "ok"}}}

    async def aclose(self) -> None:
        self.closed = True


@pytest.fixture
def fake_llm() -> FakeLLM:
    return FakeLLM()


@pytest.fixture
def fake_service(settings: Settings) -> FakeService:
    return FakeService(settings)
