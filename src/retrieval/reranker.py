"""Second-stage reranking of retrieved chunks.

Backends:

* ``flashrank`` - ONNX cross-encoder, CPU friendly (recommended default).
* ``cross_encoder`` - sentence-transformers ``CrossEncoder`` (BGE rerankers).
* ``lexical`` - deterministic query-term coverage scoring; no model download,
  used for tests and offline runs.
* ``none`` - keep the fused retrieval order.
"""

from __future__ import annotations

import asyncio
import math
import re
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from config import RerankerSettings, Settings
from retrieval.vector_store import SearchHit, tokenize
from telemetry import get_logger

logger = get_logger("retrieval.reranker")

_SENTENCE_RE = re.compile(r"[.!?]")


class RerankerUnavailableError(RuntimeError):
    """Raised when the configured reranker backend cannot be loaded."""


@runtime_checkable
class Reranker(Protocol):
    """Async reranking contract."""

    name: str

    async def rerank(
        self, query: str, hits: Sequence[SearchHit], *, top_n: int
    ) -> list[SearchHit]: ...

    async def aclose(self) -> None: ...


def _apply_scores(
    hits: Sequence[SearchHit], scores: Sequence[float], *, top_n: int
) -> list[SearchHit]:
    if len(hits) != len(scores):
        msg = f"received {len(scores)} scores for {len(hits)} hits"
        raise ValueError(msg)
    rescored = [
        hit.model_copy(update={"rerank_score": float(score), "score": float(score)})
        for hit, score in zip(hits, scores, strict=True)
    ]
    rescored.sort(key=lambda hit: hit.rerank_score if hit.rerank_score is not None else 0.0,
                  reverse=True)
    return rescored[:top_n]


class NoopReranker:
    """Keep the retrieval order, only truncating to ``top_n``."""

    name = "none"

    async def rerank(
        self, query: str, hits: Sequence[SearchHit], *, top_n: int
    ) -> list[SearchHit]:
        del query
        return sorted(hits, key=lambda hit: hit.score, reverse=True)[:top_n]

    async def aclose(self) -> None:
        return None


class LexicalReranker:
    """Deterministic query-term coverage reranker (dependency free)."""

    name = "lexical"

    async def rerank(
        self, query: str, hits: Sequence[SearchHit], *, top_n: int
    ) -> list[SearchHit]:
        return _apply_scores(hits, [self._score(query, hit) for hit in hits], top_n=top_n)

    async def aclose(self) -> None:
        return None

    @staticmethod
    def _score(query: str, hit: SearchHit) -> float:
        query_terms = set(tokenize(query))
        if not query_terms:
            return 0.0
        document_terms = Counter(tokenize(f"{hit.section or ''} {hit.text}"))
        matched = sum(1 for term in query_terms if term in document_terms)
        coverage = matched / len(query_terms)
        density = matched / math.sqrt(sum(document_terms.values()) + 1.0)
        table_bonus = 0.05 if hit.table_markdown else 0.0
        return round(min(0.95 * coverage + 0.25 * min(density, 1.0) + table_bonus, 1.0), 6)


def _sigmoid(value: float) -> float:
    if value >= 0:
        return 1.0 / (1.0 + math.exp(-value))
    exponent = math.exp(value)
    return exponent / (1.0 + exponent)


class CrossEncoderReranker:
    """sentence-transformers ``CrossEncoder`` reranker (e.g. bge-reranker-large)."""

    name = "cross_encoder"

    def __init__(self, model_name: str, *, batch_size: int = 16, device: str = "cpu") -> None:
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:  # pragma: no cover - optional extra
            msg = (
                "reranker.backend=cross_encoder requires the embeddings extra: "
                "pip install 'fin-doc-intel[embeddings]'"
            )
            raise RerankerUnavailableError(msg) from exc
        self._model: Any = CrossEncoder(model_name, device=device)
        self._batch_size = batch_size

    async def rerank(
        self, query: str, hits: Sequence[SearchHit], *, top_n: int
    ) -> list[SearchHit]:
        if not hits:
            return []
        pairs = [(query, hit.text) for hit in hits]
        logits = await asyncio.to_thread(self._predict, pairs)
        return _apply_scores(hits, [_sigmoid(float(value)) for value in logits], top_n=top_n)

    def _predict(self, pairs: list[tuple[str, str]]) -> list[float]:
        scores = self._model.predict(
            pairs, batch_size=self._batch_size, show_progress_bar=False
        )
        return [float(value) for value in scores]

    async def aclose(self) -> None:
        return None


class FlashRankReranker:
    """FlashRank ONNX cross-encoder reranker."""

    name = "flashrank"

    def __init__(self, model_name: str, *, cache_dir: str | Path | None = None) -> None:
        try:
            from flashrank import Ranker
        except ImportError as exc:  # pragma: no cover - optional extra
            msg = (
                "reranker.backend=flashrank requires the rerank extra: "
                "pip install 'fin-doc-intel[rerank]'"
            )
            raise RerankerUnavailableError(msg) from exc
        options: dict[str, Any] = {"model_name": model_name}
        if cache_dir is not None:
            resolved = Path(cache_dir)
            resolved.mkdir(parents=True, exist_ok=True)
            options["cache_dir"] = str(resolved)
        self._ranker: Any = Ranker(**options)

    async def rerank(
        self, query: str, hits: Sequence[SearchHit], *, top_n: int
    ) -> list[SearchHit]:
        if not hits:
            return []
        scores = await asyncio.to_thread(self._score, query, hits)
        return _apply_scores(hits, scores, top_n=top_n)

    def _score(self, query: str, hits: Sequence[SearchHit]) -> list[float]:
        from flashrank import RerankRequest

        passages = [
            {"id": hit.chunk_id, "text": hit.text, "meta": {"page": hit.page_start}}
            for hit in hits
        ]
        results = self._ranker.rerank(RerankRequest(query=query, passages=passages))
        by_id: dict[str, float] = {}
        for rank, result in enumerate(results):
            identifier = result.get("id")
            if identifier is None:
                identifier = result.get("corpus_id", rank)
            by_id[str(identifier)] = float(result.get("score", 0.0))
        return [by_id.get(hit.chunk_id, 0.0) for hit in hits]

    async def aclose(self) -> None:
        return None


def build_reranker(settings: Settings) -> Reranker:
    """Instantiate the configured reranker (``none`` when disabled)."""
    cfg: RerankerSettings = settings.reranker
    if not cfg.enabled or cfg.backend == "none":
        return NoopReranker()
    if cfg.backend == "lexical":
        return LexicalReranker()
    try:
        if cfg.backend == "cross_encoder":
            return CrossEncoderReranker(
                cfg.model, batch_size=cfg.batch_size, device=cfg.device
            )
        return FlashRankReranker(
            cfg.model, cache_dir=settings.paths.artifact_dir / "flashrank"
        )
    except RerankerUnavailableError:
        raise
    except Exception as exc:  # pragma: no cover - model download failures
        msg = f"failed to load reranker {cfg.model!r}: {exc}"
        raise RerankerUnavailableError(msg) from exc
