"""Automated evaluation for the agentic RAG pipeline."""

from __future__ import annotations

from evaluation.benchmark import (
    BenchmarkCase,
    BenchmarkReport,
    CaseResult,
    FaithfulnessJudge,
    FaithfulnessScore,
    GoldSource,
    VariantReport,
    citation_accuracy,
    evaluate_case,
    lexical_support,
    load_cases,
    render_ablation_table,
    run_benchmark,
    source_recall,
    summarize_variant,
    token_recall,
    write_report,
)

__all__ = [
    "BenchmarkCase",
    "BenchmarkReport",
    "CaseResult",
    "FaithfulnessJudge",
    "FaithfulnessScore",
    "GoldSource",
    "VariantReport",
    "citation_accuracy",
    "evaluate_case",
    "lexical_support",
    "load_cases",
    "render_ablation_table",
    "run_benchmark",
    "source_recall",
    "summarize_variant",
    "token_recall",
    "write_report",
]
