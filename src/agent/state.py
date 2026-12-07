"""Typed state, citation schema and API-facing result models for the agent.

The graph state is a ``TypedDict`` (LangGraph merges partial updates into it).
Timings and events use additive reducers so every node can append without
clobbering earlier work.
"""

from __future__ import annotations

import operator
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from typing import Annotated, Any, Literal, TypedDict

from pydantic import BaseModel, ConfigDict, Field

from config import (
    AgentSettings,
    ChunkingSettings,
    LLMSettings,
    RerankerSettings,
    RetrievalSettings,
)
from ingestion.chunker import ChunkKind
from llm import LLMClient
from retrieval.reranker import Reranker
from retrieval.vector_store import SearchHit, VectorIndex


class AgentStatus(StrEnum):
    OK = "ok"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    ERROR = "error"


class Citation(BaseModel):
    """A verified inline citation mapped back to retrieved metadata."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source_file: str
    page: int = Field(ge=1)
    page_end: int | None = Field(default=None, ge=1)
    chunk_id: str | None = None

    @property
    def label(self) -> str:
        if self.page_end and self.page_end != self.page:
            return f"[{self.source_file}, {self.page}-{self.page_end}]"
        return f"[{self.source_file}, {self.page}]"

    @classmethod
    def from_hit(cls, hit: SearchHit, *, page: int | None = None) -> Citation:
        return cls(
            source_file=hit.source_file,
            page=page or hit.page_start,
            page_end=hit.page_end if (page is None or page == hit.page_start) else None,
            chunk_id=hit.chunk_id,
        )


class GradeResult(BaseModel):
    """Relevance judgement for one retrieved chunk."""

    model_config = ConfigDict(extra="forbid")

    chunk_id: str
    relevance: float = Field(ge=0.0, le=1.0)
    reason: str | None = None
    graded_by: Literal["llm", "heuristic"] = "llm"


class AgentEvent(BaseModel):
    """A single progress event, streamed to the API and stored in state."""

    model_config = ConfigDict(extra="forbid")

    type: Literal[
        "node",
        "status",
        "retrieval",
        "grading",
        "rewrite",
        "answer",
        "citations",
        "warning",
        "error",
        "result",
    ]
    node: str | None = None
    message: str | None = None
    data: dict[str, Any] = Field(default_factory=dict)
    elapsed_ms: float | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(tz=UTC))


class RetrievedDocument(BaseModel):
    """Trimmed view of a retrieved chunk for API responses and reports."""

    model_config = ConfigDict(extra="forbid")

    chunk_id: str
    source_file: str
    page_start: int
    page_end: int
    section: str | None = None
    kind: ChunkKind = ChunkKind.TEXT
    score: float = 0.0
    rerank_score: float | None = None
    citation: str
    snippet: str

    @classmethod
    def from_hit(cls, hit: SearchHit, *, snippet_chars: int = 600) -> RetrievedDocument:
        snippet = hit.text.strip().replace("\n", " ")
        if len(snippet) > snippet_chars:
            snippet = snippet[:snippet_chars].rstrip() + "..."
        return cls(
            chunk_id=hit.chunk_id,
            source_file=hit.source_file,
            page_start=hit.page_start,
            page_end=hit.page_end,
            section=hit.section,
            kind=hit.kind,
            score=round(hit.score, 6),
            rerank_score=round(hit.rerank_score, 6) if hit.rerank_score is not None else None,
            citation=hit.citation_label,
            snippet=snippet,
        )


@dataclass(frozen=True, slots=True)
class AgentVariant:
    """Ablation switches; ``full`` is the production pipeline."""

    name: str = "full"
    decompose: bool = True
    hybrid: bool = True
    rerank: bool = True
    self_correction: bool = True
    expand_parent: bool = True

    @classmethod
    def baseline(cls) -> AgentVariant:
        return cls(
            name="baseline",
            decompose=False,
            hybrid=False,
            rerank=False,
            self_correction=False,
            expand_parent=False,
        )


def merge_timings(
    left: Mapping[str, float] | None, right: Mapping[str, float] | None
) -> dict[str, float]:
    """Additive reducer for per-step latencies (milliseconds)."""
    merged: dict[str, float] = {key: float(value) for key, value in (left or {}).items()}
    for key, value in (right or {}).items():
        merged[key] = round(merged.get(key, 0.0) + float(value), 3)
    return merged


class GraphState(TypedDict, total=False):
    """LangGraph state for one query."""

    query: str
    search_query: str
    sub_queries: list[str]
    doc_ids: list[str] | None
    documents: list[SearchHit]
    grades: list[GradeResult]
    citations: list[Citation]
    invalid_citations: list[str]
    retry_count: int
    rewrite_history: list[str]
    answer: str
    status: AgentStatus
    grounded: bool
    sufficient: bool
    context_chunk_ids: list[str]
    events: Annotated[list[AgentEvent], operator.add]
    timings: Annotated[dict[str, float], merge_timings]


class AgentResult(BaseModel):
    """Final, serialisable agent response."""

    model_config = ConfigDict(extra="forbid")

    query: str
    answer: str
    status: AgentStatus
    grounded: bool = False
    citations: list[Citation] = Field(default_factory=list)
    invalid_citations: list[str] = Field(default_factory=list)
    sub_queries: list[str] = Field(default_factory=list)
    retry_count: int = 0
    documents: list[RetrievedDocument] = Field(default_factory=list)
    timings: dict[str, float] = Field(default_factory=dict)

    @classmethod
    def from_state(cls, state: GraphState) -> AgentResult:
        documents = state.get("documents") or []
        return cls(
            query=str(state.get("query", "")),
            answer=str(state.get("answer", "")),
            status=state.get("status", AgentStatus.OK),
            grounded=bool(state.get("grounded", False)),
            citations=list(state.get("citations") or []),
            invalid_citations=list(state.get("invalid_citations") or []),
            sub_queries=list(state.get("sub_queries") or []),
            retry_count=int(state.get("retry_count", 0)),
            documents=[RetrievedDocument.from_hit(document) for document in documents],
            timings={
                key: round(float(value), 3)
                for key, value in (state.get("timings") or {}).items()
            },
        )

    @classmethod
    def failure(
        cls, query: str, message: str, *, timings: Mapping[str, float] | None = None
    ) -> AgentResult:
        return cls(
            query=query,
            answer=message,
            status=AgentStatus.ERROR,
            timings={key: round(float(value), 3) for key, value in (timings or {}).items()},
        )


@dataclass(frozen=True, slots=True)
class AgentDeps:
    """Everything the nodes need, injected once per graph build."""

    llm: LLMClient
    index: VectorIndex
    reranker: Reranker
    agent_settings: AgentSettings
    retrieval_settings: RetrievalSettings
    chunking_settings: ChunkingSettings
    reranker_settings: RerankerSettings
    llm_settings: LLMSettings
    variant: AgentVariant = field(default_factory=AgentVariant)
