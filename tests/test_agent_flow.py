"""End-to-end agent workflow, chunking, evaluation and API tests.

All model calls and vector search are mocked (see ``tests/conftest.py``), so the
suite runs offline and deterministically.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import httpx
import pytest

from agent.graph import build_runner
from agent.state import AgentStatus, Citation
from api.main import create_app
from config import Settings
from evaluation.benchmark import (
    BenchmarkCase,
    CaseResult,
    FaithfulnessJudge,
    GoldSource,
    citation_accuracy,
    render_ablation_table,
    source_recall,
    summarize_variant,
    token_recall,
)
from ingestion.chunker import ChunkKind, DocumentChunker, EmptyDocumentError
from ingestion.parser import PageContent, ParsedDocument, TableBlock
from retrieval.reranker import NoopReranker
from tests.conftest import FakeIndex, FakeLLM, FakeService, make_hit


def _runner(
    settings: Settings,
    llm: FakeLLM,
    hits: Sequence[Sequence[Any]],
    variant: Any = None,
) -> Any:
    return build_runner(
        settings=settings,
        llm=llm,
        index=FakeIndex(hits),
        reranker=NoopReranker(),
        variant=variant,
    )


def _document(*, text: str, tables: list[TableBlock] | None = None) -> ParsedDocument:
    return ParsedDocument(
        doc_id="doc-1",
        source_file="10-K.pdf",
        source_path="/corpus/10-K.pdf",
        parser="test",
        pages=[
            PageContent(page_number=4, text=text, tables=tables or []),
            PageContent(
                page_number=5,
                text="Operating income declined to $1.2 billion in fiscal 2023.",
            ),
        ],
    )


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
def test_settings_read_env_overrides(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("FDI_CONFIG_FILE", str(tmp_path / "missing.yaml"))
    monkeypatch.setenv("FDI_RETRIEVAL__TOP_K_FINAL", "9")
    monkeypatch.setenv("FDI_AGENT__MAX_RETRIES", "1")
    current = Settings(_env_file=None)
    assert current.retrieval.top_k_final == 9
    assert current.agent.max_retries == 1
    assert current.embeddings.backend in {"hash", "sentence_transformers"}


# --------------------------------------------------------------------------- #
# Chunking
# --------------------------------------------------------------------------- #
async def test_chunker_keeps_tables_atomic_and_linked(settings: Settings) -> None:
    markdown = "| Year | Revenue |\n| --- | --- |\n| 2023 | 5.1 |\n| 2022 | 4.7 |"
    document = _document(
        text="Revenue grew across both years.\n\n[[table:0]]\n\nMargins were stable.",
        tables=[TableBlock(index=0, markdown=markdown, page_number=4, caption="Table 1")],
    )
    result = await DocumentChunker(settings).chunk(document)

    tables = [chunk for chunk in result.children if chunk.kind is ChunkKind.TABLE]
    assert len(tables) == 1
    assert tables[0].table_markdown == markdown
    assert markdown in tables[0].text
    assert tables[0].page_start == 4

    parent_ids = {parent.chunk_id for parent in result.parents}
    assert parent_ids
    assert all(child.parent_id in parent_ids for child in result.children)
    assert all(child.parent_text for child in result.children)
    assert result.n_children > 1


async def test_chunker_rejects_documents_without_text(settings: Settings) -> None:
    empty = ParsedDocument(
        doc_id="scanned",
        source_file="scan.pdf",
        source_path="/corpus/scan.pdf",
        parser="test",
        pages=[PageContent(page_number=1, text="   ")],
    )
    with pytest.raises(EmptyDocumentError):
        await DocumentChunker(settings).chunk(empty)


# --------------------------------------------------------------------------- #
# Agent workflow
# --------------------------------------------------------------------------- #
async def test_happy_path_maps_citations(settings: Settings, fake_llm: FakeLLM) -> None:
    fake_llm.sub_queries = ["FY2023 revenue", "consolidated revenue"]
    fake_llm.grader_batches = [[0.95, 0.9]]
    fake_llm.answer = "Fiscal 2023 revenue was $5.1 billion [10-K.pdf, 12]."
    hits = [make_hit(), make_hit(chunk_id="doc-1:c00002", text="Operating income fell.")]

    result = await _runner(settings, fake_llm, [hits]).run("What was FY2023 revenue?")

    assert result.status is AgentStatus.OK
    assert result.grounded is True
    assert result.retry_count == 0
    assert [citation.page for citation in result.citations] == [12]
    assert result.citations[0].chunk_id == "doc-1:c00001"
    assert len(result.documents) == 2
    assert result.timings["total_ms"] > 0
    assert result.timings["retrieval_ms"] >= 0
    # max_sub_queries=2 in the test settings: the original query plus one expansion.
    assert result.sub_queries == ["What was FY2023 revenue?", "FY2023 revenue"]


async def test_hallucinated_citation_is_flagged_and_removed(
    settings: Settings, fake_llm: FakeLLM
) -> None:
    fake_llm.grader_batches = [[0.95, 0.9]]
    fake_llm.answer = "Revenue reached $5.1 billion [10-K.pdf, 99]."
    hits = [make_hit(), make_hit(chunk_id="doc-1:c00002")]

    result = await _runner(settings, fake_llm, [hits]).run("FY2023 revenue?")

    assert result.status is AgentStatus.OK
    assert result.grounded is False
    assert result.citations == []
    assert "[unverified source]" in result.answer
    assert "[10-K.pdf, 99]" in result.invalid_citations


async def test_self_correction_retries_then_answers(
    settings: Settings, fake_llm: FakeLLM
) -> None:
    fake_llm.grader_batches = [[0.1, 0.1], [0.9, 0.85]]
    fake_llm.rewrite_query = "FY2023 consolidated statements of operations revenue"
    fake_llm.answer = "Revenue was $5.1 billion [10-K.pdf, 12]."
    hits = [make_hit(), make_hit(chunk_id="doc-1:c00002")]
    index = FakeIndex([hits])

    runner = build_runner(
        settings=settings, llm=fake_llm, index=index, reranker=NoopReranker()
    )
    result = await runner.run("How much revenue in FY2023?")

    assert result.retry_count == 1
    assert result.status is AgentStatus.OK
    assert result.grounded is True
    assert len(index.calls) == 2
    assert index.calls[1]["query"] == fake_llm.rewrite_query
    assert fake_llm.kinds.count("rewrite") == 1
    assert fake_llm.kinds.count("grade") == 2


async def test_insufficient_evidence_after_max_retries(
    settings: Settings, fake_llm: FakeLLM
) -> None:
    fake_llm.grader_batches = [[0.05, 0.1], [0.0, 0.2], [0.1, 0.0]]
    fake_llm.rewrite_query = "revenue recognition policy note"
    hits = [make_hit(text="This exhibit lists subsidiaries."), make_hit(chunk_id="doc-1:c00002")]
    index = FakeIndex([hits])

    runner = build_runner(
        settings=settings, llm=fake_llm, index=index, reranker=NoopReranker()
    )
    result = await runner.run("What was the FY2019 revenue?")

    assert result.status is AgentStatus.INSUFFICIENT_EVIDENCE
    assert result.retry_count == settings.agent.max_retries
    assert result.answer == settings.agent.insufficient_evidence_message
    assert result.citations == []
    assert result.grounded is False
    assert len(index.calls) == settings.agent.max_retries + 1
    assert fake_llm.kinds.count("rewrite") == settings.agent.max_retries
    assert fake_llm.kinds.count("generate") == 0


async def test_self_correction_disabled_in_baseline_variant(
    settings: Settings, fake_llm: FakeLLM
) -> None:
    from agent.state import AgentVariant

    fake_llm.grader_batches = [[0.1, 0.1]]
    fake_llm.answer = "Revenue was $5.1 billion [10-K.pdf, 12]."
    index = FakeIndex([[make_hit(), make_hit(chunk_id="doc-1:c00002")]])

    runner = build_runner(
        settings=settings,
        llm=fake_llm,
        index=index,
        reranker=NoopReranker(),
        variant=AgentVariant.baseline(),
    )
    result = await runner.run("FY2023 revenue?")

    assert len(index.calls) == 1  # no retry
    assert result.retry_count == 0
    assert result.status is AgentStatus.OK
    assert index.calls[0]["use_sparse"] is False


async def test_runner_returns_error_instead_of_raising(
    settings: Settings, fake_llm: FakeLLM
) -> None:
    class BrokenIndex(FakeIndex):
        async def hybrid_search(self, *args: Any, **kwargs: Any) -> list[Any]:
            raise RuntimeError("qdrant exploded")

    runner = build_runner(
        settings=settings, llm=fake_llm, index=BrokenIndex(), reranker=NoopReranker()
    )
    result = await runner.run("FY2023 revenue?")

    assert result.status is AgentStatus.INSUFFICIENT_EVIDENCE
    assert result.answer == settings.agent.insufficient_evidence_message


async def test_sanitize_citations_accepts_page_ranges() -> None:
    from agent.nodes import sanitize_citations

    hit = make_hit(page=3)
    hit = hit.model_copy(update={"page_end": 5})
    answer, citations, invalid = sanitize_citations("See the table [10-K.pdf, 3-5].", [hit])

    assert not invalid
    assert len(citations) == 1
    assert citations[0].page_end == 5
    assert "[10-K.pdf, 3-5]" in answer


# --------------------------------------------------------------------------- #
# Evaluation
# --------------------------------------------------------------------------- #
async def test_faithfulness_judge_lexical_fallback(settings: Settings) -> None:
    judge = FaithfulnessJudge(None, llm_settings=settings.llm, enabled=False)
    context = ["Total revenue for fiscal 2023 was $5.1 billion."]

    supported = await judge.score("Revenue was $5.1 billion [10-K.pdf, 12].", context)
    unsupported = await judge.score("Revenue was $9.9 billion [10-K.pdf, 12].", context)

    assert supported.score == 1.0
    assert supported.method == "lexical"
    assert unsupported.score == 0.0


def test_benchmark_metrics_and_ablation_table() -> None:
    hit = make_hit(text="Total revenue for fiscal 2023 was $5.1 billion.")
    case = BenchmarkCase(
        id="q1",
        question="What was FY2023 revenue?",
        gold_answer="Total revenue for fiscal 2023 was $5.1 billion.",
        gold_sources=[GoldSource(source_file="10-K.pdf", page=12)],
    )
    assert token_recall(case.gold_answer, hit.text) == 1.0
    assert source_recall([hit], case.gold_sources) == 1.0
    assert citation_accuracy([Citation(source_file="10-K.pdf", page=12)], case.gold_sources) == 1.0

    result = CaseResult(
        case_id="q1",
        variant="full",
        question=case.question,
        answer="Revenue was $5.1 billion [10-K.pdf, 12].",
        faithfulness=0.9,
        context_recall=1.0,
        source_recall=1.0,
        citation_accuracy=1.0,
        timings={"total_ms": 1200.0, "retrieval_ms": 30.0},
    )
    report = summarize_variant("full", [result])

    assert report.p95_latency_s == 1.2
    assert report.cases == 1
    assert report.mean_retries == 0.0

    table = render_ablation_table([report])
    assert "| full |" in table
    assert "p95 Latency (s)" in table
    assert "p95 retrieval (ms)" in table


# --------------------------------------------------------------------------- #
# API
# --------------------------------------------------------------------------- #
async def test_query_and_stream_endpoints(settings: Settings) -> None:
    service = FakeService(settings)
    app = create_app(settings=settings, service=service)
    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post("/query", json={"query": "What was revenue?"})
        assert response.status_code == 200, response.text
        assert response.json()["answer"] == service.answer
        assert response.json()["citations"] == []

        async with client.stream(
            "POST", "/query/stream", json={"query": "What was revenue?"}
        ) as stream:
            assert stream.status_code == 200
            assert stream.headers["content-type"].startswith("text/event-stream")
            body = (await stream.aread()).decode()

        assert "event: node" in body
        assert "event: result" in body
        payload = json.loads(
            next(
                line.removeprefix("data: ")
                for line in body.splitlines()
                if line.startswith("data: ") and '"answer"' in line
            )
        )
        assert payload["data"]["answer"] == service.answer

        health = await client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"


async def test_query_returns_503_when_service_is_unavailable(settings: Settings) -> None:
    app = create_app(settings=settings, service=None)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post("/query", json={"query": "revenue?"})
        assert response.status_code == 503
        assert "service unavailable" in response.json()["detail"]
        health = await client.get("/health")
        assert health.json()["status"] == "degraded"


async def test_query_returns_503_without_llm_credentials(make_settings: Any) -> None:
    settings = make_settings(api_key=None)
    app = create_app(settings=settings, service=FakeService(settings))
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post("/query", json={"query": "revenue?"})
        assert response.status_code == 503
        assert "OPENAI_API_KEY" in response.json()["detail"]


async def test_in_memory_hybrid_index_roundtrip(settings: Settings) -> None:
    from embeddings import build_embedder
    from retrieval.vector_store import build_index

    embedder = build_embedder(settings)
    index = build_index(settings, embedder)
    try:
        chunks = await DocumentChunker(settings, embedder).chunk(
            _document(text="Revenue grew across both years.\n\nMargins were stable.")
        )
        indexed = await index.upsert(chunks.children)
        assert indexed == len(chunks.children)
        assert await index.count() == len(chunks.children)

        hits = await index.hybrid_search("fiscal 2023 revenue", top_k=3)
        assert hits
        assert any("revenue" in hit.text.lower() for hit in hits)
        assert hits[0].source_file == "10-K.pdf"

        await index.delete_document("doc-1")
        assert await index.count() == 0
    finally:
        await index.aclose()
        await embedder.aclose()


async def test_ingest_rejects_non_pdf(settings: Settings) -> None:
    app = create_app(settings=settings, service=FakeService(settings))
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post(
            "/ingest",
            files={"file": ("notes.txt", b"not a pdf", "text/plain")},
        )
        assert response.status_code == 415
