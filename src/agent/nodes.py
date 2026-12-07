"""Agent nodes: decomposition, retrieval, grading, rewriting, generation, citation checks.

Each node is a small async function returning a partial :class:`GraphState`.
Every node records its own latency and appends :class:`AgentEvent` entries, which
makes the SSE stream and the ablation timings fall out of the same run.

Self-correction contract
------------------------
``grade`` sets ``sufficient``. ``graph.route_after_grade`` sends insufficient
results to ``rewrite`` until ``agent.max_retries`` is exhausted, then to
``generate``, which returns the configured "insufficient evidence" answer
instead of letting the model guess.
"""

from __future__ import annotations

import re
import time
from collections.abc import Iterable, Sequence
from typing import Any

from agent.state import (
    AgentDeps,
    AgentEvent,
    AgentStatus,
    Citation,
    GradeResult,
    GraphState,
)
from llm import LLMError, Message, extract_json
from retrieval.vector_store import SearchHit, tokenize
from telemetry import (
    STEP_CITATION_CHECK,
    STEP_DECOMPOSE,
    STEP_GENERATION,
    STEP_GRADING,
    STEP_RERANK,
    STEP_RETRIEVAL,
    STEP_REWRITE,
    get_logger,
)

logger = get_logger("agent.nodes")

_CITATION_RE = re.compile(r"\[([^\[\],\n]{1,120}?),\s*(\d{1,4})(?:\s*[-–]\s*(\d{1,4}))?\]")
_MAX_SUB_QUERY_CHARS = 300
_MAX_RELEVANT_CHARS = 900
_MAX_GRADER_CHARS = 1200

DECOMPOSE_SYSTEM = (
    "You are a retrieval planner for financial and technical filings (10-K, 10-Q, 8-K, "
    "prospectuses, technical manuals).\n"
    "Split the user's question into focused, self-contained search queries.\n"
    "Rules:\n"
    "- Return at most {max_queries} queries.\n"
    "- Preserve tickers, fiscal periods, units and table names verbatim "
    "(e.g. 'FY2023', '$ millions', 'Note 12').\n"
    "- Each query must be useful on its own for dense + keyword retrieval.\n"
    "- If the question is already atomic, return it unchanged as the only query.\n"
    "- Never answer the question.\n"
    'Respond with JSON only: {{"sub_queries": ["query one", "query two"]}}'
)

GRADE_SYSTEM = (
    "You are a strict evidence grader for retrieval-augmented question answering.\n"
    "The user message lists numbered chunks. Score every chunk for how much it helps "
    "answer the question.\n"
    "Scoring rubric:\n"
    "- 1.0: directly states the answer (including inside a table).\n"
    "- 0.7-0.9: contains most of the evidence or the exact figures needed.\n"
    "- 0.4-0.6: related context that narrows the search but cannot answer alone.\n"
    "- 0.0-0.3: unrelated, boilerplate, table of contents or a different period/entity.\n"
    "Be conservative: a chunk about the right company but the wrong fiscal year is at most 0.3.\n"
    "Return one score per chunk number, as compact JSON with no commentary:\n"
    '{"grades": {"1": 0.9, "2": 0.0}}'
)

REWRITE_SYSTEM = (
    "You rewrite failed search queries for financial document retrieval.\n"
    "The previous query did not retrieve enough relevant evidence.\n"
    "Rules:\n"
    "- Keep the user's intent, entities, tickers and fiscal periods.\n"
    "- Add domain vocabulary that filings actually use (e.g. 'consolidated statements of "
    "operations', 'segment reporting', 'Note', 'MD&A', 'risk factors').\n"
    "- Do not repeat any previous query verbatim.\n"
    "- Return one query only.\n"
    'Respond with JSON only: {{"query": "rewritten query", "rationale": "why"}}'
)

ANSWER_SYSTEM = (
    "You are a financial analyst answering questions using ONLY the provided document "
    "context.\n"
    "Hard requirements:\n"
    "1. Every factual sentence must end with one or more inline citations copied exactly "
    "from the context block headers, in the form [source_file, page].\n"
    "2. Never invent a file name, page number, figure, period or entity that is not in the "
    "context.\n"
    "3. If the context does not contain the answer, say so plainly and stop; do not "
    "speculate or use outside knowledge.\n"
    "4. Quote numbers with their units and period exactly as reported; when a table holds the "
    "answer, cite the table's page.\n"
    "5. Be concise (<= 250 words), use short paragraphs or bullet points, and prefer exact "
    "figures over adjectives."
)


def _elapsed_ms(started: float) -> float:
    return round((time.perf_counter() - started) * 1000.0, 3)


def _clean_query(value: str) -> str:
    return " ".join(value.strip().strip("\"'").split())[:_MAX_SUB_QUERY_CHARS]


def _parse_grades(payload: Any, documents: Sequence[SearchHit]) -> dict[str, GradeResult]:
    """Parse grader output into ``chunk_id -> GradeResult``.

    Accepts a map keyed by chunk number or chunk id (``{"1": 0.9}``) as well as the
    older list form; small local models rarely reproduce long ids verbatim, so the
    chunk number is the primary key. Unknown keys are dropped and scores clamped.
    """
    entries = payload.get("grades") if isinstance(payload, dict) else payload
    by_position = {str(index): doc.chunk_id for index, doc in enumerate(documents, start=1)}
    valid = set(by_position.values())

    def resolve(key: Any) -> str | None:
        text = str(key).strip()
        return text if text in valid else by_position.get(text)

    def to_score(value: Any) -> float | None:
        if isinstance(value, dict):
            value = value.get("relevance", value.get("score"))
        try:
            return min(max(float(value), 0.0), 1.0)
        except (TypeError, ValueError):
            return None

    pairs: list[tuple[Any, Any, Any]] = []
    if isinstance(entries, dict):
        pairs = [(key, value, None) for key, value in entries.items()]
    elif isinstance(entries, list):
        for entry in entries:
            if isinstance(entry, dict):
                key = entry.get("chunk_id", entry.get("index", entry.get("id")))
                pairs.append((key, entry.get("relevance", entry.get("score")), entry.get("reason")))
    else:
        raise ValueError("grader response has no 'grades' map or list")

    grades: dict[str, GradeResult] = {}
    for key, value, reason in pairs:
        if key is None:
            continue
        chunk_id = resolve(key)
        score = to_score(value)
        if chunk_id is None or score is None:
            continue
        grades[chunk_id] = GradeResult(
            chunk_id=chunk_id,
            relevance=score,
            reason=(str(reason)[:300] or None) if reason else None,
            graded_by="llm",
        )
    if not grades:
        raise ValueError("grader response contained no usable scores")
    return grades


def _heuristic_relevance(query: str, hit: SearchHit) -> float:
    """Lexical fallback grader used when the LLM is unavailable or returns junk."""
    query_terms = set(tokenize(query))
    if not query_terms:
        return 0.0
    document_terms = set(tokenize(f"{hit.section or ''} {hit.text}"))
    coverage = len(query_terms & document_terms) / len(query_terms)
    bonus = 0.05 if hit.table_markdown else 0.0
    time_match = 0.05 if any(term.isdigit() for term in query_terms & document_terms) else 0.0
    return round(min(coverage * 0.9 + bonus + time_match, 1.0), 4)


def sanitize_citations(
    answer: str, documents: Sequence[SearchHit]
) -> tuple[str, list[Citation], list[str]]:
    """Validate inline citations against retrieved metadata.

    Citations whose file/page pair cannot be mapped to a retrieved chunk are
    replaced in the text with ``[unverified source]`` and reported separately, so
    a fabricated reference is never presented as real.
    """
    valid: list[Citation] = []
    invalid: list[str] = []
    seen: set[tuple[str, int, int | None]] = set()

    def replace(match: re.Match[str]) -> str:
        source_file = match.group(1).strip()
        page = int(match.group(2))
        page_end = int(match.group(3)) if match.group(3) else None
        for document in documents:
            if document.source_file.lower() != source_file.lower():
                continue
            low = min(document.page_start, document.page_end)
            high = max(document.page_start, document.page_end)
            if low <= page <= high:
                key = (document.source_file, page, page_end)
                if key not in seen:
                    seen.add(key)
                    valid.append(
                        Citation(
                            source_file=document.source_file,
                            page=page,
                            page_end=page_end if page_end and page_end <= high else None,
                            chunk_id=document.chunk_id,
                        )
                    )
                return match.group(0)
        marker = match.group(0)
        if marker not in invalid:
            invalid.append(marker)
        return "[unverified source]"

    sanitized = _CITATION_RE.sub(replace, answer)
    return sanitized, valid, invalid


class AgentNodes:
    """Node implementations bound to injected dependencies."""

    def __init__(self, deps: AgentDeps) -> None:
        self._deps = deps

    # --------------------------------------------------------- decompose
    async def decompose(self, state: GraphState) -> dict[str, Any]:
        started = time.perf_counter()
        query = state["query"]
        cases = self._deps.variant.decompose and self._deps.agent_settings.max_sub_queries > 1
        sub_queries = [query]
        used_llm = False
        if cases:
            system = DECOMPOSE_SYSTEM.format(max_queries=self._deps.agent_settings.max_sub_queries)
            try:
                raw = await self._deps.llm.complete(
                    [Message("system", system), Message("user", f"Question: {query}")],
                    temperature=0.0,
                    max_tokens=400,
                )
                payload = extract_json(raw)
                candidates = payload.get("sub_queries") if isinstance(payload, dict) else payload
                if isinstance(candidates, list):
                    cleaned = [
                        _clean_query(str(item))
                        for item in candidates
                        if isinstance(item, str) and item.strip()
                    ]
                    if cleaned:
                        sub_queries = list(dict.fromkeys([query, *cleaned]))[
                            : self._deps.agent_settings.max_sub_queries
                        ]
                        used_llm = True
            except (LLMError, ValueError) as exc:
                logger.warning(
                    "query decomposition failed, using the original query",
                    extra={"extra_fields": {"error": str(exc)}},
                )
        elapsed = _elapsed_ms(started)
        return {
            "sub_queries": sub_queries,
            "search_query": query,
            "retry_count": int(state.get("retry_count", 0)),
            "rewrite_history": list(state.get("rewrite_history") or []),
            "events": [
                AgentEvent(
                    type="node",
                    node="decompose",
                    message=(
                        f"decomposed into {len(sub_queries)} quer"
                        f"{'y' if len(sub_queries) == 1 else 'ies'}"
                    ),
                    data={"sub_queries": sub_queries, "used_llm": used_llm},
                    elapsed_ms=elapsed,
                )
            ],
            "timings": {STEP_DECOMPOSE: elapsed},
        }

    # ----------------------------------------------------------- retrieve
    async def retrieve(self, state: GraphState) -> dict[str, Any]:
        started = time.perf_counter()
        queries = list(dict.fromkeys(state.get("sub_queries") or [state["query"]]))
        doc_ids = state.get("doc_ids") or None
        retrieval_settings = self._deps.retrieval_settings

        collected: dict[str, SearchHit] = {}
        per_query: dict[str, int] = {}
        for query in queries:
            try:
                hits = await self._deps.index.hybrid_search(
                    query,
                    top_k=retrieval_settings.top_k_fused,
                    doc_ids=doc_ids,
                    use_sparse=self._deps.variant.hybrid,
                )
            except Exception as exc:  # transport/dimension failures must not 500 the request
                logger.error(
                    "retrieval failed",
                    extra={"extra_fields": {"query": query, "error": str(exc)}},
                )
                hits = []
            per_query[query] = len(hits)
            for hit in hits:
                existing = collected.get(hit.chunk_id)
                if existing is None or hit.score > existing.score:
                    collected[hit.chunk_id] = hit
        retrieval_ms = _elapsed_ms(started)

        candidates = sorted(collected.values(), key=lambda hit: hit.score, reverse=True)
        rerank_started = time.perf_counter()
        if self._deps.variant.rerank and candidates:
            try:
                documents = await self._deps.reranker.rerank(
                    state.get("search_query") or state["query"],
                    candidates,
                    top_n=min(
                        self._deps.reranker_settings.top_n,
                        retrieval_settings.top_k_final,
                    ),
                )
            except Exception as exc:
                logger.error(
                    "reranking failed, keeping fused order",
                    extra={"extra_fields": {"error": str(exc)}},
                )
                documents = candidates[: retrieval_settings.top_k_final]
        else:
            documents = candidates[: retrieval_settings.top_k_final]
        rerank_ms = _elapsed_ms(rerank_started)

        if self._deps.variant.expand_parent and retrieval_settings.expand_parent:
            documents = [document.expanded() for document in documents]
        documents = _cap_per_document(documents, retrieval_settings.max_chunks_per_doc)[
            : retrieval_settings.top_k_final
        ]

        elapsed = _elapsed_ms(started)
        return {
            "documents": documents,
            "events": [
                AgentEvent(
                    type="retrieval",
                    node="retrieve",
                    message=f"retrieved {len(documents)} chunks for {len(queries)} queries",
                    data={
                        "per_query_hits": per_query,
                        "candidates": len(candidates),
                        "chunk_ids": [document.chunk_id for document in documents],
                    },
                    elapsed_ms=elapsed,
                )
            ],
            "timings": {STEP_RETRIEVAL: retrieval_ms, STEP_RERANK: rerank_ms},
        }

    # -------------------------------------------------------------- grade
    async def grade(self, state: GraphState) -> dict[str, Any]:
        started = time.perf_counter()
        documents = list(state.get("documents") or [])
        query = state["query"]
        settings = self._deps.agent_settings
        heuristic = {
            document.chunk_id: _heuristic_relevance(query, document) for document in documents
        }
        grades: dict[str, GradeResult] = {}
        used_llm = False

        if documents:
            system = GRADE_SYSTEM
            user = (
                f"Question: {query}\n\n"
                + "\n\n".join(
                    f"CHUNK {position} | {document.chunk_id} | {document.source_file} page "
                    f"{document.page_label} | section: {document.section or 'n/a'}\n"
                    f"{document.text[:_MAX_GRADER_CHARS]}"
                    for position, document in enumerate(documents, start=1)
                )
            )
            try:
                raw = await self._deps.llm.complete(
                    [Message("system", system), Message("user", user)],
                    temperature=self._deps.llm_settings.judge_temperature,
                    max_tokens=400,
                    model=self._deps.llm_settings.effective_judge_model,
                )
                grades = _parse_grades(extract_json(raw), documents)
                used_llm = True
            except (LLMError, ValueError) as exc:
                logger.warning(
                    "LLM grading failed, falling back to lexical relevance",
                    extra={"extra_fields": {"error": str(exc)}},
                )

        for chunk_id, score in heuristic.items():
            grades.setdefault(
                chunk_id,
                GradeResult(
                    chunk_id=chunk_id,
                    relevance=round(score, 4),
                    reason="lexical coverage fallback",
                    graded_by="heuristic",
                ),
            )

        ordered = [
            grades[document.chunk_id]
            for document in documents
            if document.chunk_id in grades
        ]
        relevant = [grade for grade in ordered if grade.relevance >= settings.relevance_threshold]
        # When the grader itself broke, proceed with the retrieved evidence and let
        # generation plus citation checks guard the answer instead of failing closed.
        sufficient = (
            len(relevant) >= settings.min_relevant_chunks if used_llm else bool(ordered)
        )
        elapsed = _elapsed_ms(started)
        return {
            "grades": ordered,
            "sufficient": sufficient,
            "events": [
                AgentEvent(
                    type="grading",
                    node="grade",
                    message=(
                        f"{len(relevant)}/{len(ordered)} chunks above "
                        f"{settings.relevance_threshold:.2f}; "
                        f"{'sufficient' if sufficient else 'insufficient'} evidence"
                    ),
                    data={
                        "sufficient": sufficient,
                        "graded_by": "llm" if used_llm else "heuristic",
                        "scores": {grade.chunk_id: grade.relevance for grade in ordered},
                    },
                    elapsed_ms=elapsed,
                )
            ],
            "timings": {STEP_GRADING: elapsed},
        }

    # ------------------------------------------------------------ rewrite
    async def rewrite(self, state: GraphState) -> dict[str, Any]:
        started = time.perf_counter()
        settings = self._deps.agent_settings
        previous_query = state.get("search_query") or state["query"]
        history = list(dict.fromkeys([*(state.get("rewrite_history") or []), previous_query]))
        retry_count = int(state.get("retry_count", 0)) + 1
        new_query: str | None = None

        try:
            grades = {grade.chunk_id: grade for grade in (state.get("grades") or [])}
            weak = [
                f"- {document.source_file} p.{document.page_label}: "
                f"{grades[document.chunk_id].reason or 'not relevant'}"
                for document in (state.get("documents") or [])[:4]
                if document.chunk_id in grades
            ]
            user = (
                f"Question: {state['query']}\n"
                f"Rejected queries: {history}\n"
                f"Why the retrieved chunks were rejected:\n"
                + ("\n".join(weak) or "- no relevant chunks were retrieved")
            )
            raw = await self._deps.llm.complete(
                [Message("system", REWRITE_SYSTEM), Message("user", user)],
                temperature=0.0,
                max_tokens=300,
            )
            payload = extract_json(raw)
            candidate = payload.get("query") if isinstance(payload, dict) else payload
            if isinstance(candidate, str) and candidate.strip():
                new_query = _clean_query(candidate)
        except (LLMError, ValueError) as exc:
            logger.warning(
                "query rewrite failed, using a heuristic rewrite",
                extra={"extra_fields": {"error": str(exc)}},
            )

        if not new_query or new_query in history:
            sections = " ".join(
                dict.fromkeys(
                    document.section
                    for document in (state.get("documents") or [])
                    if document.section
                )
            )
            suffixes = [
                "consolidated financial statements notes",
                "management discussion and analysis",
                "segment and revenue breakdown table",
            ]
            suffix = sections.strip() or suffixes[min(retry_count - 1, len(suffixes) - 1)]
            new_query = _clean_query(f"{state['query']} {suffix}")

        elapsed = _elapsed_ms(started)
        return {
            "search_query": new_query,
            "sub_queries": [new_query],
            "retry_count": retry_count,
            "rewrite_history": history,
            "events": [
                AgentEvent(
                    type="rewrite",
                    node="rewrite",
                    message=f"retry {retry_count}/{settings.max_retries}: {new_query}",
                    data={"query": new_query, "retry": retry_count},
                    elapsed_ms=elapsed,
                )
            ],
            "timings": {STEP_REWRITE: elapsed},
        }

    # ----------------------------------------------------------- generate
    async def generate(self, state: GraphState) -> dict[str, Any]:
        started = time.perf_counter()
        settings = self._deps.agent_settings
        documents = list(state.get("documents") or [])
        self_correcting = self._deps.variant.self_correction
        sufficient = bool(state.get("sufficient"))
        blocked = not documents or (self_correcting and not sufficient)

        if blocked:
            elapsed = _elapsed_ms(started)
            return {
                "answer": settings.insufficient_evidence_message,
                "status": AgentStatus.INSUFFICIENT_EVIDENCE,
                "citations": [],
                "grounded": False,
                "context_chunk_ids": [],
                "events": [
                    AgentEvent(
                        type="status",
                        node="generate",
                        message="insufficient evidence after self-correction retries",
                        data={
                            "retries": int(state.get("retry_count", 0)),
                            "documents": len(documents),
                            "sufficient": sufficient,
                        },
                        elapsed_ms=elapsed,
                    )
                ],
                "timings": {STEP_GENERATION: elapsed},
            }

        context, included = self._build_context(documents)
        user_prompt = (
            f"QUESTION:\n{state['query']}\n\n"
            f"CONTEXT (each block header carries the citation to use):\n{context}\n\n"
            "Answer the question now. Cite every factual sentence with the exact "
            "[source_file, page] label from the block header."
        )
        try:
            answer = await self._deps.llm.complete(
                [Message("system", ANSWER_SYSTEM), Message("user", user_prompt)],
                temperature=self._deps.llm_settings.temperature,
                max_tokens=self._deps.llm_settings.max_tokens,
            )
            status = AgentStatus.OK
        except LLMError as exc:
            elapsed = _elapsed_ms(started)
            logger.error("answer generation failed", extra={"extra_fields": {"error": str(exc)}})
            return {
                "answer": (
                    "The answer could not be generated because the language model request "
                    "failed. Please retry."
                ),
                "status": AgentStatus.ERROR,
                "citations": [],
                "grounded": False,
                "context_chunk_ids": [document.chunk_id for document in included],
                "events": [
                    AgentEvent(
                        type="error",
                        node="generate",
                        message="language model request failed",
                        data={"error": str(exc)[:300]},
                        elapsed_ms=elapsed,
                    )
                ],
                "timings": {STEP_GENERATION: elapsed},
            }

        elapsed = _elapsed_ms(started)
        return {
            "answer": answer.strip(),
            "status": status,
            "context_chunk_ids": [document.chunk_id for document in included],
            "events": [
                AgentEvent(
                    type="answer",
                    node="generate",
                    message=f"generated a {len(answer.split())}-word answer",
                    data={"chunks_in_context": len(included)},
                    elapsed_ms=elapsed,
                )
            ],
            "timings": {STEP_GENERATION: elapsed},
        }

    # ------------------------------------------------------------- verify
    async def verify(self, state: GraphState) -> dict[str, Any]:
        started = time.perf_counter()
        answer = str(state.get("answer", ""))
        documents = list(state.get("documents") or [])
        status = state.get("status", AgentStatus.OK)
        require = self._deps.agent_settings.require_citations

        if status is AgentStatus.INSUFFICIENT_EVIDENCE:
            sanitized = answer
            citations: list[Citation] = []
            invalid: list[str] = []
            grounded = False
        else:
            sanitized, citations, invalid = sanitize_citations(answer, documents)
            grounded = bool(citations) and not invalid

        events = [
            AgentEvent(
                type="citations",
                node="verify",
                message=(
                    f"{len(citations)} verified citation(s), {len(invalid)} invalid"
                    if status is not AgentStatus.INSUFFICIENT_EVIDENCE
                    else "no citations for an insufficient-evidence answer"
                ),
                data={
                    "citations": [citation.label for citation in citations],
                    "invalid": invalid,
                    "grounded": grounded,
                },
                elapsed_ms=_elapsed_ms(started),
            )
        ]
        if require and status is AgentStatus.OK and not grounded:
            events.append(
                AgentEvent(
                    type="warning",
                    node="verify",
                    message=(
                        "answer is not grounded: no citation could be mapped to a retrieved chunk"
                    ),
                    data={"invalid_citations": invalid},
                )
            )
        return {
            "answer": sanitized,
            "citations": citations,
            "invalid_citations": invalid,
            "grounded": grounded,
            "events": events,
            "timings": {STEP_CITATION_CHECK: _elapsed_ms(started)},
        }

    # ------------------------------------------------------------ helpers
    def _build_context(self, documents: Sequence[SearchHit]) -> tuple[str, list[SearchHit]]:
        budget = self._deps.agent_settings.max_context_tokens
        chars_per_token = self._deps.chunking_settings.chars_per_token
        blocks: list[str] = []
        included: list[SearchHit] = []
        for document in documents:
            label = (
                f"{document.citation_label} | {document.section or 'n/a'} | "
                f"type={document.kind.value}"
            )
            cost = max(1, int(len(document.text) / chars_per_token))
            if included and cost > budget:
                continue
            body = document.text
            if cost > budget:  # always give the model at least one source
                allowed = max(int(budget * chars_per_token), 800)
                body = body[:allowed].rstrip() + "\n[...truncated...]"
                cost = budget
            blocks.append(f"{label}\n{body}")
            included.append(document)
            budget -= cost
            if budget <= 0:
                break
        return "\n\n---\n\n".join(blocks), included


def _cap_per_document(documents: Iterable[SearchHit], limit: int) -> list[SearchHit]:
    counts: dict[str, int] = {}
    kept: list[SearchHit] = []
    for document in documents:
        used = counts.get(document.doc_id, 0)
        if used >= limit:
            continue
        counts[document.doc_id] = used + 1
        kept.append(document)
    return kept
