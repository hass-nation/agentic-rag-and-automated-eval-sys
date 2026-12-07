"""Latency instrumentation and structured logging.

The ``RequestTimer`` is passed through the agent graph as plain
``dict[str, float]`` values (milliseconds) so it survives LangGraph's state
merging and can be aggregated by the benchmark runner.
"""

from __future__ import annotations

import json
import logging
import math
import sys
import time
from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from typing import Any, Final

LOGGER_NAME: Final = "fin_doc_intel"

# Canonical step names. Keeping them as constants avoids silent typos in
# dashboards and the ablation table.
STEP_DECOMPOSE: Final = "decompose_ms"
STEP_RETRIEVAL: Final = "retrieval_ms"
STEP_RERANK: Final = "rerank_ms"
STEP_GRADING: Final = "grading_ms"
STEP_REWRITE: Final = "rewrite_ms"
STEP_GENERATION: Final = "generation_ms"
STEP_CITATION_CHECK: Final = "citation_check_ms"
STEP_TOTAL: Final = "total_ms"
STEP_PARSE: Final = "parse_ms"
STEP_CHUNK: Final = "chunk_ms"
STEP_EMBED: Final = "embed_ms"
STEP_UPSERT: Final = "upsert_ms"

LATENCY_STEPS: Final = (STEP_RETRIEVAL, STEP_RERANK, STEP_GENERATION, STEP_TOTAL)


def get_logger(name: str | None = None) -> logging.Logger:
    """Return the package logger (or a child of it)."""
    if not name:
        return logging.getLogger(LOGGER_NAME)
    return logging.getLogger(f"{LOGGER_NAME}.{name}")


class JsonFormatter(logging.Formatter):
    """Minimal JSON log formatter suitable for container log collectors."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": datetime.fromtimestamp(record.created, tz=UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        for key, value in getattr(record, "extra_fields", {}).items():
            payload[key] = value
        return json.dumps(payload, ensure_ascii=False, default=str)


def configure_logging(level: str = "INFO", *, json_logs: bool = False) -> None:
    """Configure the package logger once, without touching third-party loggers."""
    logger = logging.getLogger(LOGGER_NAME)
    logger.setLevel(level.upper())
    logger.propagate = False
    if logger.handlers:
        for handler in logger.handlers:
            handler.setFormatter(JsonFormatter() if json_logs else _text_formatter())
        return
    handler = logging.StreamHandler(stream=sys.stdout)
    handler.setFormatter(JsonFormatter() if json_logs else _text_formatter())
    logger.addHandler(handler)


def _text_formatter() -> logging.Formatter:
    return logging.Formatter("%(asctime)s %(levelname)-7s %(name)s :: %(message)s")


def percentile(samples: Sequence[float], q: float) -> float:
    """Linear-interpolated percentile (``q`` in ``(0, 100]``)."""
    if not samples:
        return 0.0
    if not 0 < q <= 100:
        msg = f"percentile requires 0 < q <= 100, got {q}"
        raise ValueError(msg)
    ordered = sorted(float(value) for value in samples)
    if len(ordered) == 1:
        return ordered[0]
    rank = (q / 100.0) * (len(ordered) - 1)
    lower = math.floor(rank)
    upper = math.ceil(rank)
    if lower == upper:
        return ordered[lower]
    weight = rank - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


class RequestTimer:
    """Accumulates per-step latency for a single request."""

    __slots__ = ("_started_at", "_steps")

    def __init__(self) -> None:
        self._started_at = time.perf_counter()
        self._steps: dict[str, float] = {}

    @contextmanager
    def step(self, name: str) -> Iterator[None]:
        """Record elapsed wall time into ``name`` (additive for loops)."""
        started = time.perf_counter()
        try:
            yield
        finally:
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            self._steps[name] = self._steps.get(name, 0.0) + elapsed_ms

    def add(self, name: str, elapsed_ms: float) -> None:
        self._steps[name] = self._steps.get(name, 0.0) + max(elapsed_ms, 0.0)

    def elapsed_ms(self) -> float:
        return (time.perf_counter() - self._started_at) * 1000.0

    def snapshot(self, *, include_total: bool = True) -> dict[str, float]:
        data = {name: round(value, 3) for name, value in self._steps.items()}
        if include_total:
            data[STEP_TOTAL] = round(self.elapsed_ms(), 3)
        return data


class LatencyRecorder:
    """Collects latency samples across requests for aggregate reporting."""

    def __init__(self) -> None:
        self._samples: dict[str, list[float]] = defaultdict(list)

    def add(self, step: str, elapsed_ms: float) -> None:
        self._samples[step].append(float(elapsed_ms))

    def extend(self, timings: Mapping[str, float]) -> None:
        for step, elapsed_ms in timings.items():
            self.add(step, elapsed_ms)

    def samples(self, step: str) -> list[float]:
        return list(self._samples.get(step, []))

    def mean(self, step: str) -> float:
        values = self._samples.get(step, [])
        return sum(values) / len(values) if values else 0.0

    def p95(self, step: str) -> float:
        return percentile(self._samples.get(step, []), 95.0)

    def p50(self, step: str) -> float:
        return percentile(self._samples.get(step, []), 50.0)

    def summary(self, steps: Sequence[str] = LATENCY_STEPS) -> dict[str, dict[str, float]]:
        return {
            step: {
                "n": float(len(self._samples.get(step, []))),
                "mean_ms": round(self.mean(step), 3),
                "p50_ms": round(self.p50(step), 3),
                "p95_ms": round(self.p95(step), 3),
            }
            for step in steps
        }
