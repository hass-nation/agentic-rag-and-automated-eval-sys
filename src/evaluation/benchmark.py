"""Automated benchmark harness: faithfulness, context recall, citation accuracy, p95 latency.

The runner executes the same agent graph under several ablation variants and
emits a Markdown table plus a JSON report. Metric definitions (also documented
in the README):

* **Faithfulness** - fraction of answer claims supported by the retrieved
  context. Judged by the LLM when available, otherwise by lexical entailment
  (content-token coverage with exact-number matching).
* **Context Recall** - fraction of the reference answer's content tokens that
  appear in the retrieved context (or of ``reference_contexts`` when provided).
* **Source Recall** - fraction of gold ``(file, page)`` sources present in the
  retrieved set (page window of +/-1).
* **Citation Accuracy** - fraction of gold sources actually cited by the answer.
* **p95 latency** - 95th percentile end-to-end latency in seconds.

Run it with ``fin-doc-intel-bench`` or ``python -m evaluation.benchmark``.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import statistics
import sys
import time
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from agent.graph import AgentRunner, build_runner
from agent.state import AgentStatus, AgentVariant
from config import LLMSettings, Settings, load_settings
from embeddings import build_embedder
from llm import LLMClient, Message, build_llm, extract_json
from retrieval.reranker import build_reranker
from retrieval.vector_store import SearchHit, build_index
from telemetry import (
    STEP_GENERATION,
    STEP_RERANK,
    STEP_RETRIEVAL,
    STEP_TOTAL,
    LatencyRecorder,
    configure_logging,
    get_logger,
    percentile,
)

logger = get_logger("evaluation.benchmark")

_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\"'\[])")
_CITATION_MARKER_RE = re.compile(r"\[[^\[\]]{1,160}?,\s*\d{1,4}(?:\s*[-–]\s*\d{1,4})?\]")
_NUMBER_RE = re.compile(r"\d[\d,]*(?:\.\d+)?")
_CONTENT_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have",
        "in", "is", "it", "its", "of", "on", "or", "that", "the", "their", "this", "to",
        "was", "were", "which", "with", "we", "our", "us", "they", "these", "those",
    }
)


# --------------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------------- #
class GoldSource(BaseModel):
    """A ground-truth citation location."""

    model_config = ConfigDict(extra="forbid")

    source_file: str
    page: int = Field(ge=1)
    page_end: int | None = Field(default=None, ge=1)


class BenchmarkCase(BaseModel):
    """One evaluation question with its ground truth."""

    model_config = ConfigDict(extra="forbid")

    id: str
    question: str
    gold_answer: str
    gold_sources: list[GoldSource] = Field(default_factory=list)
    reference_contexts: list[str] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)


def load_cases(path: Path) -> list[BenchmarkCase]:
    """Load a JSONL benchmark file (blank lines and ``#`` comments are skipped)."""
    if not path.is_file():
        msg = f"benchmark dataset not found: {path}"
        raise FileNotFoundError(msg)
    cases: list[BenchmarkCase] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        try:
            cases.append(BenchmarkCase.model_validate(json.loads(stripped)))
        except (json.JSONDecodeError, ValueError) as exc:
            msg = f"invalid benchmark case at {path}:{line_number}: {exc}"
            raise ValueError(msg) from exc
    if not cases:
        msg = f"benchmark dataset {path} contains no cases"
        raise ValueError(msg)
    return cases


# --------------------------------------------------------------------------- #
# Metric primitives
# --------------------------------------------------------------------------- #
def content_tokens(text: str) -> list[str]:
    return [
        token
        for token in _CONTENT_TOKEN_RE.findall(text.lower())
        if token not in _STOPWORDS and len(token) > 1
    ]


def numbers(text: str) -> set[str]:
    return {match.replace(",", "") for match in _NUMBER_RE.findall(text)}


def split_claims(answer: str) -> list[str]:
    """Split an answer into atomic claims (citation markers removed)."""
    cleaned = _CITATION_MARKER_RE.sub(" ", answer)
    claims: list[str] = []
    for line in cleaned.splitlines():
        line = line.strip().lstrip("-*• ").strip()
        if not line:
            continue
        for sentence in _SENTENCE_RE.split(line):
            sentence = sentence.strip()
            # Numerals tokenise to single characters, so short numeric claims such
            # as "Revenue was $5.1 billion." must still count as claims.
            if len(content_tokens(sentence)) >= 2 or numbers(sentence):
                claims.append(sentence)
    return claims


def lexical_support(claim: str, context: str) -> bool:
    """Content-token coverage with exact-number matching."""
    claim_tokens = content_tokens(claim)
    if not claim_tokens:
        return True
    context_tokens = set(content_tokens(context))
    context_numbers = numbers(context)
    if any(value not in context_numbers for value in numbers(claim)):
        return False
    covered = sum(1 for token in claim_tokens if token in context_tokens)
    return covered / len(claim_tokens) >= 0.6


def token_recall(reference: str, context: str) -> float:
    """Set-based recall of reference content tokens in the retrieved context."""
    reference_tokens = set(content_tokens(reference))
    if not reference_tokens:
        return 0.0
    context_tokens = set(content_tokens(context))
    return len(reference_tokens & context_tokens) / len(reference_tokens)


def source_recall(hits: Sequence[SearchHit], gold_sources: Sequence[GoldSource]) -> float:
    """1.0 when the retrieved set covers an accepted gold location.

    ``gold_sources`` lists every page where the fact is stated, because filings
    repeat figures in the summary and again in the detailed statement; a case
    counts as recalled when any of those pages is retrieved (file match, page
    within +/-1) and as missed when none is.
    """
    if not gold_sources:
        return 0.0
    for gold in gold_sources:
        for hit in hits:
            if hit.source_file.lower() != gold.source_file.lower():
                continue
            low, high = min(hit.page_start, hit.page_end), max(hit.page_start, hit.page_end)
            if low - 1 <= gold.page <= high + 1:
                return 1.0
    return 0.0


def citation_accuracy(
    citations: Sequence[Any], gold_sources: Sequence[GoldSource]
) -> float:
    """1.0 when the answer cites an accepted gold location.

    Citing any page where the fact is stated is accurate and citing none of them
    is not, so a correct answer that points at the summary table is not punished
    for skipping the detailed statement that repeats the same figure. ``page_end``
    is honoured for citations that span a printed range.
    """
    if not gold_sources or not citations:
        return 0.0
    for gold in gold_sources:
        for citation in citations:
            page = int(getattr(citation, "page", 0))
            page_end = getattr(citation, "page_end", None)
            high = int(page_end) if page_end else page
            if (
                str(getattr(citation, "source_file", "")).lower() == gold.source_file.lower()
                and page - 1 <= gold.page <= high + 1
            ):
                return 1.0
    return 0.0


# --------------------------------------------------------------------------- #
# Faithfulness judging
# --------------------------------------------------------------------------- #
class FaithfulnessScore(BaseModel):
    model_config = ConfigDict(extra="forbid")

    score: float = Field(ge=0.0, le=1.0)
    supported: int = 0
    total: int = 0
    method: str = "lexical"


FAITHFULNESS_SYSTEM = (
    "You are a strict faithfulness auditor for retrieval-augmented answers.\n"
    "You receive numbered CLAIMS and the CONTEXT the answer was allowed to use.\n"
    "A claim is supported only if the context states it (or a table in the context "
    "contains the exact figures). Numeric values must match exactly.\n"
    "Citations, hedging and restatements of the question are not claims.\n"
    'Respond with JSON only: {{"supported": [true, false, ...]}} with one boolean per '
    "claim, in order."
)


class FaithfulnessJudge:
    """LLM judge with a deterministic lexical fallback."""

    def __init__(
        self,
        llm: LLMClient | None,
        *,
        llm_settings: LLMSettings,
        enabled: bool = True,
    ) -> None:
        self._llm = llm
        self._llm_settings = llm_settings
        self._enabled = enabled and llm is not None

    @property
    def enabled(self) -> bool:
        return self._enabled

    async def score(self, answer: str, contexts: Sequence[str]) -> FaithfulnessScore:
        claims = split_claims(answer)
        if not claims:
            return FaithfulnessScore(score=1.0, supported=0, total=0, method="empty")
        context = "\n\n".join(contexts)
        if self._enabled and self._llm is not None:
            try:
                return await self._judge_with_llm(claims, context)
            except Exception as exc:  # the judge must never abort a benchmark run
                logger.warning(
                    "LLM faithfulness judge failed, using lexical entailment",
                    extra={"extra_fields": {"error": str(exc)}},
                )
        supported = sum(1 for claim in claims if lexical_support(claim, context))
        return FaithfulnessScore(
            score=round(supported / len(claims), 4),
            supported=supported,
            total=len(claims),
            method="lexical",
        )

    async def _judge_with_llm(self, claims: Sequence[str], context: str) -> FaithfulnessScore:
        if self._llm is None:  # pragma: no cover - guarded by caller
            raise ValueError("no judge model configured")
        numbered = "\n".join(f"{index + 1}. {claim}" for index, claim in enumerate(claims))
        user = (
            f"CLAIMS:\n{numbered}\n\n"
            f"CONTEXT:\n{context[:12000]}\n\n"
            "Return one boolean per claim."
        )
        raw = await self._llm.complete(
            [Message("system", FAITHFULNESS_SYSTEM), Message("user", user)],
            temperature=self._llm_settings.judge_temperature,
            max_tokens=400,
            model=self._llm_settings.effective_judge_model,
        )
        payload = extract_json(raw)
        flags = payload.get("supported") if isinstance(payload, dict) else payload
        if not isinstance(flags, list) or len(flags) != len(claims):
            raise ValueError("judge returned a malformed 'supported' list")
        supported = sum(1 for flag in flags if bool(flag))
        return FaithfulnessScore(
            score=round(supported / len(claims), 4),
            supported=supported,
            total=len(claims),
            method="llm",
        )


# --------------------------------------------------------------------------- #
# Reports
# --------------------------------------------------------------------------- #
class CaseResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    case_id: str
    variant: str
    question: str
    answer: str = ""
    status: AgentStatus = AgentStatus.OK
    faithfulness: float = 0.0
    context_recall: float = 0.0
    source_recall: float = 0.0
    citation_accuracy: float = 0.0
    retries: int = 0
    timings: dict[str, float] = Field(default_factory=dict)
    error: str | None = None


class VariantReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    cases: int
    faithfulness: float
    context_recall: float
    source_recall: float
    citation_accuracy: float
    p95_latency_s: float
    mean_latency_s: float
    answer_rate: float
    insufficient_rate: float
    error_rate: float
    mean_retries: float
    per_step_p95_ms: dict[str, float] = Field(default_factory=dict)


class BenchmarkReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    generated_at: datetime
    dataset: str
    judge: str
    cases: int
    variants: list[VariantReport]
    results: list[CaseResult]
    markdown: str
    json_path: str | None = None
    markdown_path: str | None = None


def summarize_variant(name: str, results: Sequence[CaseResult]) -> VariantReport:
    usable = [result for result in results if result.error is None]
    latencies = [result.timings.get(STEP_TOTAL, 0.0) for result in usable]
    recorder = LatencyRecorder()
    for result in usable:
        recorder.extend(result.timings)
    total = len(usable)

    def mean_of(values: Sequence[float]) -> float:
        return round(sum(values) / len(values), 4) if values else 0.0

    return VariantReport(
        name=name,
        cases=len(results),
        faithfulness=mean_of([result.faithfulness for result in usable]),
        context_recall=mean_of([result.context_recall for result in usable]),
        source_recall=mean_of([result.source_recall for result in usable]),
        citation_accuracy=mean_of([result.citation_accuracy for result in usable]),
        p95_latency_s=round(percentile(latencies, 95.0) / 1000.0, 3),
        mean_latency_s=round(statistics.fmean(latencies) / 1000.0, 3) if latencies else 0.0,
        answer_rate=round(
            sum(1 for result in usable if result.status is AgentStatus.OK) / total, 4
        )
        if total
        else 0.0,
        insufficient_rate=round(
            sum(
                1
                for result in usable
                if result.status is AgentStatus.INSUFFICIENT_EVIDENCE
            )
            / total,
            4,
        )
        if total
        else 0.0,
        error_rate=round((len(results) - total) / len(results), 4) if results else 0.0,
        mean_retries=mean_of([float(result.retries) for result in usable]),
        per_step_p95_ms={
            step: round(recorder.p95(step), 2)
            for step in (STEP_RETRIEVAL, STEP_RERANK, STEP_GENERATION, STEP_TOTAL)
            if recorder.samples(step)
        },
    )


def render_ablation_table(variants: Sequence[VariantReport]) -> str:
    """Render the Markdown ablation + latency tables."""
    lines = [
        "| Variant | Faithfulness | Context Recall | Source Recall | Citation Acc. | "
        "p95 Latency (s) | Mean Latency (s) | Answer Rate | Mean Retries | Cases |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for variant in variants:
        lines.append(
            f"| {variant.name} | {variant.faithfulness:.3f} | {variant.context_recall:.3f} | "
            f"{variant.source_recall:.3f} | {variant.citation_accuracy:.3f} | "
            f"{variant.p95_latency_s:.3f} | {variant.mean_latency_s:.3f} | "
            f"{variant.answer_rate:.3f} | {variant.mean_retries:.2f} | {variant.cases} |"
        )
    lines.extend(
        [
            "",
            "| Variant | p95 retrieval (ms) | p95 rerank (ms) | p95 generation (ms) | "
            "p95 end-to-end (ms) |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for variant in variants:
        steps = variant.per_step_p95_ms
        lines.append(
            f"| {variant.name} | {steps.get(STEP_RETRIEVAL, 0.0):.1f} | "
            f"{steps.get(STEP_RERANK, 0.0):.1f} | {steps.get(STEP_GENERATION, 0.0):.1f} | "
            f"{steps.get(STEP_TOTAL, 0.0):.1f} |"
        )
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Runner
# --------------------------------------------------------------------------- #
async def evaluate_case(
    *,
    runner: AgentRunner,
    case: BenchmarkCase,
    variant: str,
    judge: FaithfulnessJudge,
) -> CaseResult:
    started = time.perf_counter()
    try:
        result, state = await runner.run_with_state(case.question)
    except Exception as exc:  # one bad case must not abort the benchmark
        logger.exception("benchmark case failed", extra={"extra_fields": {"case": case.id}})
        return CaseResult(
            case_id=case.id,
            variant=variant,
            question=case.question,
            error=str(exc)[:500],
            timings={STEP_TOTAL: round((time.perf_counter() - started) * 1000.0, 3)},
        )
    hits: list[SearchHit] = list(state.get("documents") or [])
    contexts = [hit.text for hit in hits]
    fidelity = await judge.score(result.answer, contexts)
    reference = "\n".join(case.reference_contexts) if case.reference_contexts else case.gold_answer
    return CaseResult(
        case_id=case.id,
        variant=variant,
        question=case.question,
        answer=result.answer,
        status=result.status,
        faithfulness=fidelity.score,
        context_recall=round(token_recall(reference, "\n".join(contexts)), 4),
        source_recall=round(source_recall(hits, case.gold_sources), 4),
        citation_accuracy=round(citation_accuracy(result.citations, case.gold_sources), 4),
        retries=result.retry_count,
        timings=result.timings,
    )


async def run_benchmark(
    *,
    cases: Sequence[BenchmarkCase],
    runners: Mapping[str, AgentRunner],
    judge: FaithfulnessJudge,
    dataset_name: str = "custom",
) -> BenchmarkReport:
    """Run every case under every variant and build the report."""
    results: list[CaseResult] = []
    for variant_name, runner in runners.items():
        logger.info(
            "running variant",
            extra={"extra_fields": {"variant": variant_name, "cases": len(cases)}},
        )
        for case in cases:
            results.append(
                await evaluate_case(
                    runner=runner, case=case, variant=variant_name, judge=judge
                )
            )
    variants = [
        summarize_variant(name, [result for result in results if result.variant == name])
        for name in runners
    ]
    markdown = render_ablation_table(variants)
    return BenchmarkReport(
        generated_at=datetime.now(tz=UTC),
        dataset=dataset_name,
        judge="llm+lexical-fallback" if judge.enabled else "lexical",
        cases=len(cases),
        variants=variants,
        results=results,
        markdown=markdown,
    )


def write_report(report: BenchmarkReport, output_dir: Path) -> BenchmarkReport:
    """Persist the JSON report and Markdown tables, returning their paths."""
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = report.generated_at.strftime("%Y%m%dT%H%M%SZ")
    json_path = output_dir / f"benchmark-{stem}.json"
    md_path = output_dir / f"benchmark-{stem}.md"
    json_path.write_text(
        json.dumps(report.model_dump(mode="json"), indent=2), encoding="utf-8"
    )
    md_path.write_text(
        "# Ablation report\n\n"
        f"- Generated: {report.generated_at.isoformat()}\n"
        f"- Dataset: {report.dataset} ({report.cases} cases)\n"
        f"- Faithfulness judge: {report.judge}\n\n"
        f"{report.markdown}\n",
        encoding="utf-8",
    )
    return report.model_copy(
        update={"json_path": str(json_path), "markdown_path": str(md_path)}
    )


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
VARIANTS: dict[str, AgentVariant] = {
    "baseline": AgentVariant.baseline(),
    "hybrid": AgentVariant(
        name="hybrid",
        decompose=False,
        hybrid=True,
        rerank=False,
        self_correction=False,
        expand_parent=False,
    ),
    "hybrid_rerank": AgentVariant(
        name="hybrid_rerank",
        decompose=True,
        hybrid=True,
        rerank=True,
        self_correction=False,
        expand_parent=True,
    ),
    "full": AgentVariant(name="full"),
}


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="fin-doc-intel-bench",
        description="Run the RAG ablation benchmark (baseline vs full pipeline).",
    )
    parser.add_argument("--config", type=Path, default=None, help="YAML settings file")
    parser.add_argument("--dataset", type=Path, default=None, help="JSONL benchmark cases")
    parser.add_argument(
        "--variants",
        default="baseline,full",
        help=f"comma-separated variants from: {', '.join(VARIANTS)} (or 'all')",
    )
    parser.add_argument("--limit", type=int, default=None, help="evaluate only N cases")
    parser.add_argument("--out", type=Path, default=None, help="output directory")
    parser.add_argument("--no-judge", action="store_true", help="lexical faithfulness only")
    return parser.parse_args(argv)


def _select_variants(spec: str) -> dict[str, AgentVariant]:
    if spec.strip() == "all":
        return dict(VARIANTS)
    selected: dict[str, AgentVariant] = {}
    for name in (part.strip() for part in spec.split(",")):
        if not name:
            continue
        if name not in VARIANTS:
            msg = f"unknown variant {name!r}; choose from {', '.join(VARIANTS)}"
            raise SystemExit(msg)
        selected[name] = VARIANTS[name]
    if not selected:
        msg = "at least one variant is required"
        raise SystemExit(msg)
    return selected


async def _run_async(args: argparse.Namespace, settings: Settings) -> int:
    dataset_path = args.dataset or settings.evaluation.dataset_path
    cases = load_cases(dataset_path)
    if args.limit is not None:
        cases = cases[: max(args.limit, 1)]

    llm = build_llm(settings)
    embedder = build_embedder(settings)
    index = build_index(settings, embedder)
    reranker = build_reranker(settings)
    try:
        await index.ensure_collection()
        runners = {
            name: build_runner(
                settings=settings, llm=llm, index=index, reranker=reranker, variant=variant
            )
            for name, variant in _select_variants(args.variants).items()
        }
        judge = FaithfulnessJudge(
            None if args.no_judge else llm,
            llm_settings=settings.llm,
            enabled=not args.no_judge and settings.evaluation.judge_enabled,
        )
        report = await run_benchmark(
            cases=cases,
            runners=runners,
            judge=judge,
            dataset_name=str(dataset_path),
        )
    finally:
        await index.aclose()
        await embedder.aclose()
        await reranker.aclose()
        await llm.aclose()

    output_dir = args.out or settings.evaluation.output_dir
    report = write_report(report, output_dir)
    print(report.markdown)
    print(f"\nJSON: {report.json_path}\nMarkdown: {report.markdown_path}")
    return 0


def run(argv: Sequence[str] | None = None) -> None:
    """Console entry point."""
    args = _parse_args(argv)
    settings = load_settings(args.config) if args.config else Settings()
    configure_logging(settings.observability.log_level, json_logs=False)
    if not settings.llm_configured:
        print(
            "OPENAI_API_KEY is not configured. Export it (or use --no-judge with a local "
            "endpoint via FDI_LLM__BASE_URL) and retry.",
            file=sys.stderr,
        )
        raise SystemExit(2)
    try:
        exit_code = asyncio.run(_run_async(args, settings))
    except (FileNotFoundError, ValueError) as exc:
        print(f"benchmark error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
    raise SystemExit(exit_code)


if __name__ == "__main__":  # pragma: no cover
    run()
