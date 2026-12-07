"""LangGraph state machine with a bounded self-correction cycle.

Flow::

    decompose -> retrieve -> grade --(sufficient)------------------> generate -> verify -> END
                                |--(insufficient, retries left)---> rewrite --^
                                `--(insufficient, retries spent)---> generate (graceful stop)

The cycle is bounded twice: ``route_after_grade`` refuses to rewrite once
``retry_count >= max_retries``, and the invocation carries a LangGraph
``recursion_limit`` so a misconfigured graph can never loop unbounded.
"""

from __future__ import annotations

import time
from collections.abc import AsyncIterator, Mapping, Sequence
from typing import Any, Literal, cast

from langgraph.graph import END, StateGraph

from agent.nodes import AgentNodes
from agent.state import (
    AgentDeps,
    AgentEvent,
    AgentResult,
    AgentStatus,
    AgentVariant,
    GraphState,
)
from config import Settings
from llm import LLMClient
from retrieval.reranker import Reranker
from retrieval.vector_store import VectorIndex
from telemetry import STEP_TOTAL, get_logger

logger = get_logger("agent.graph")

MAX_GRAPH_STEPS = 40


class AgentGraphError(RuntimeError):
    """Raised when the graph cannot be compiled or invoked."""


def build_agent_graph(deps: AgentDeps) -> Any:
    """Compile the state graph for the given dependencies."""
    nodes = AgentNodes(deps)
    builder = StateGraph(GraphState)
    builder.add_node("decompose", nodes.decompose)
    builder.add_node("retrieve", nodes.retrieve)
    builder.add_node("grade", nodes.grade)
    builder.add_node("rewrite", nodes.rewrite)
    builder.add_node("generate", nodes.generate)
    builder.add_node("verify", nodes.verify)

    builder.set_entry_point("decompose")
    builder.add_edge("decompose", "retrieve")
    builder.add_edge("retrieve", "grade")

    def route_after_grade(state: GraphState) -> Literal["generate", "rewrite"]:
        if state.get("sufficient"):
            return "generate"
        if not deps.variant.self_correction:
            return "generate"
        if int(state.get("retry_count", 0)) >= deps.agent_settings.max_retries:
            return "generate"
        return "rewrite"

    builder.add_conditional_edges(
        "grade", route_after_grade, {"generate": "generate", "rewrite": "rewrite"}
    )
    builder.add_edge("rewrite", "retrieve")
    builder.add_edge("generate", "verify")
    builder.add_edge("verify", END)
    return builder.compile()


class AgentRunner:
    """Convenience facade for invoking and streaming the compiled graph."""

    def __init__(self, deps: AgentDeps, graph: Any = None) -> None:
        self._deps = deps
        self._graph = graph if graph is not None else build_agent_graph(deps)

    @property
    def deps(self) -> AgentDeps:
        return self._deps

    async def run(self, query: str, *, doc_ids: Sequence[str] | None = None) -> AgentResult:
        result, _state = await self.run_with_state(query, doc_ids=doc_ids)
        return result

    async def run_with_state(
        self, query: str, *, doc_ids: Sequence[str] | None = None
    ) -> tuple[AgentResult, GraphState]:
        """Run the graph and return both the public result and the raw final state.

        The benchmark uses the raw state to score faithfulness and recall against
        the exact retrieved chunks (the result only carries snippets).
        """
        started = time.perf_counter()
        state, error = await self._invoke(query, doc_ids=doc_ids)
        timings = dict(state.get("timings") or {})
        timings[STEP_TOTAL] = round((time.perf_counter() - started) * 1000.0, 3)
        if error is not None:
            return AgentResult.failure(query, error, timings=timings), state
        result = AgentResult.from_state(state)
        return result.model_copy(update={"timings": timings}), state

    async def stream(
        self, query: str, *, doc_ids: Sequence[str] | None = None
    ) -> AsyncIterator[AgentEvent]:
        """Yield progress events, then a final ``result`` event."""
        started = time.perf_counter()
        initial = self._initial_state(query, doc_ids=doc_ids)
        accumulated: dict[str, Any] = dict(initial)
        failed: str | None = None

        try:
            async for update in self._graph.astream(
                initial, self._config(), stream_mode="updates"
            ):
                for _node_name, payload in _iter_updates(update):
                    for event in payload.get("events") or []:
                        yield event
                    _merge_into(accumulated, payload)
        except Exception as exc:  # streaming must terminate cleanly
            logger.exception("agent stream failed", extra={"extra_fields": {"query": query}})
            failed = f"agent execution failed: {exc}"
            yield AgentEvent(
                type="error",
                node=None,
                message="agent execution failed",
                data={"error": str(exc)[:300]},
            )

        timings = dict(accumulated.get("timings") or {})
        timings[STEP_TOTAL] = round((time.perf_counter() - started) * 1000.0, 3)
        accumulated["timings"] = timings
        if failed is not None:
            result = AgentResult.failure(query, failed, timings=timings)
        else:
            result = AgentResult.from_state(cast(GraphState, accumulated))
        yield AgentEvent(
            type="result",
            node="verify",
            message=result.answer[:200],
            data=result.model_dump(mode="json"),
            elapsed_ms=timings[STEP_TOTAL],
        )

    async def _invoke(
        self, query: str, *, doc_ids: Sequence[str] | None
    ) -> tuple[GraphState, str | None]:
        try:
            state = await self._graph.ainvoke(
                self._initial_state(query, doc_ids=doc_ids), self._config()
            )
        except Exception as exc:
            logger.exception("agent invocation failed", extra={"extra_fields": {"query": query}})
            return (
                GraphState(query=query, status=AgentStatus.ERROR),
                f"agent execution failed: {exc}",
            )
        if not isinstance(state, Mapping):
            return (
                GraphState(query=query, status=AgentStatus.ERROR),
                "agent returned an invalid state",
            )
        return cast(GraphState, dict(state)), None

    def _config(self) -> dict[str, Any]:
        retries = max(int(self._deps.agent_settings.max_retries), 0)
        return {"recursion_limit": min(MAX_GRAPH_STEPS, 2 * retries + 8)}

    @staticmethod
    def _initial_state(query: str, *, doc_ids: Sequence[str] | None) -> GraphState:
        return GraphState(
            query=query,
            search_query=query,
            sub_queries=[query],
            doc_ids=list(doc_ids) if doc_ids else None,
            documents=[],
            grades=[],
            citations=[],
            invalid_citations=[],
            retry_count=0,
            rewrite_history=[],
            answer="",
            status=AgentStatus.OK,
            grounded=False,
            sufficient=False,
            context_chunk_ids=[],
            events=[],
            timings={},
        )


def _iter_updates(update: Any) -> list[tuple[str, dict[str, Any]]]:
    if not isinstance(update, Mapping):
        return []
    items: list[tuple[str, dict[str, Any]]] = []
    for node_name, payload in update.items():
        if isinstance(payload, Mapping):
            items.append((str(node_name), dict(payload)))
    return items


def _merge_into(accumulated: dict[str, Any], payload: Mapping[str, Any]) -> None:
    for key, value in payload.items():
        if key == "timings" and isinstance(value, Mapping):
            timings = dict(accumulated.get("timings") or {})
            for step, elapsed in value.items():
                timings[str(step)] = round(float(elapsed), 3)
            accumulated["timings"] = timings
        elif key == "events":
            continue
        else:
            accumulated[key] = value


def build_runner(
    *,
    settings: Settings,
    llm: LLMClient,
    index: VectorIndex,
    reranker: Reranker,
    variant: AgentVariant | None = None,
) -> AgentRunner:
    """Assemble dependencies and compile the graph for one pipeline variant."""
    deps = AgentDeps(
        llm=llm,
        index=index,
        reranker=reranker,
        agent_settings=settings.agent,
        retrieval_settings=settings.retrieval,
        chunking_settings=settings.chunking,
        reranker_settings=settings.reranker,
        llm_settings=settings.llm,
        variant=variant or AgentVariant(),
    )
    return AgentRunner(deps)
