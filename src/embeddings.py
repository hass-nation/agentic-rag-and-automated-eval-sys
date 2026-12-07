"""Dense text embedders.

Backends:

* ``sentence_transformers`` - production BGE/E5 style embeddings (extra).
* ``hash`` - deterministic signed feature hashing with L2 normalisation,
  dependency-free and useful for tests, CI and offline demos.

Both are async: blocking model inference runs in a worker thread.
"""

from __future__ import annotations

import asyncio
import hashlib
import math
import re
from collections import Counter
from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from config import EmbeddingSettings, Settings
from telemetry import get_logger

logger = get_logger("embeddings")

_TOKEN_RE = re.compile(r"[a-z0-9]+")


class EmbeddingUnavailableError(RuntimeError):
    """Raised when the configured embedding backend cannot be loaded."""


@runtime_checkable
class TextEmbedder(Protocol):
    """Async embedder used by ingestion and retrieval."""

    @property
    def dimension(self) -> int: ...

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...

    async def embed_query(self, text: str) -> list[float]: ...

    async def aclose(self) -> None: ...


def _normalise(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(value * value for value in vector))
    if norm == 0.0:
        return vector
    return [value / norm for value in vector]


class HashEmbedder:
    """Signed hashing embedder (a deterministic, dependency-free TF vector).

    Not a semantic model: it exists so the pipeline, tests and offline demos run
    without downloading weights. Use ``sentence_transformers`` in production.
    """

    def __init__(self, dimension: int = 384) -> None:
        if dimension <= 0:
            msg = "dimension must be positive"
            raise ValueError(msg)
        self._dimension = dimension

    @property
    def dimension(self) -> int:
        return self._dimension

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    async def embed_query(self, text: str) -> list[float]:
        return self._embed(text)

    async def aclose(self) -> None:
        return None

    def _embed(self, text: str) -> list[float]:
        vector = [0.0] * self._dimension
        for token, count in Counter(_TOKEN_RE.findall(text.lower())).items():
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
            bucket = int.from_bytes(digest, "big")
            index = bucket % self._dimension
            sign = 1.0 if (bucket >> 63) & 1 else -1.0
            vector[index] += sign * (1.0 + math.log(count))
        return _normalise(vector)


class SentenceTransformerEmbedder:
    """Dense embeddings from a ``sentence-transformers`` model."""

    def __init__(self, model_name: str, *, batch_size: int = 32, device: str = "cpu") -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover - depends on optional extra
            msg = (
                "embeddings.backend=sentence_transformers requires the embeddings extra: "
                "pip install 'fin-doc-intel[embeddings]'"
            )
            raise EmbeddingUnavailableError(msg) from exc
        self._model: SentenceTransformer = SentenceTransformer(model_name, device=device)
        self._batch_size = batch_size
        self._dimension = int(
            self._model.get_sentence_embedding_dimension() or self._model.encode("x").shape[-1]
        )
        logger.info(
            "loaded embedding model",
            extra={"extra_fields": {"model": model_name, "dimension": self._dimension}},
        )

    @property
    def dimension(self) -> int:
        return self._dimension

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        return await asyncio.to_thread(self._encode, list(texts))

    async def embed_query(self, text: str) -> list[float]:
        vectors = await asyncio.to_thread(self._encode, [text])
        return vectors[0]

    async def aclose(self) -> None:
        return None

    def _encode(self, texts: list[str]) -> list[list[float]]:
        vectors = self._model.encode(
            texts,
            batch_size=self._batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return [[float(value) for value in vector] for vector in vectors]


def build_embedder(settings: Settings) -> TextEmbedder:
    """Instantiate the configured embedder."""
    cfg: EmbeddingSettings = settings.embeddings
    if cfg.backend == "hash":
        return HashEmbedder(cfg.dimension)
    try:
        return SentenceTransformerEmbedder(
            cfg.model, batch_size=cfg.batch_size, device=cfg.device
        )
    except EmbeddingUnavailableError:
        raise
    except Exception as exc:  # pragma: no cover - download/runtime failures
        msg = f"failed to load embedding model {cfg.model!r}: {exc}"
        raise EmbeddingUnavailableError(msg) from exc
