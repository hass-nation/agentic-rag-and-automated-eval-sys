"""Async hybrid retrieval over Qdrant (dense + sparse BM25) with RRF fusion.

Design notes
------------
* Sparse vectors are produced by :class:`BM25Encoder`, a small self-contained
  BM25 implementation whose vocabulary is persisted to disk so document and
  query encodings stay consistent across restarts. Dense vectors come from a
  :class:`embeddings.TextEmbedder`.
* Qdrant performs server-side reciprocal rank fusion. If the deployment does
  not support the Query API (older server), the index falls back to client-side
  RRF over two independent searches.
* ``InMemoryVectorIndex`` implements the same protocol for tests, local demos
  and CI without a container.
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import re
import uuid
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field
from qdrant_client import AsyncQdrantClient, models

from config import QdrantSettings, RetrievalSettings, Settings
from embeddings import TextEmbedder
from ingestion.chunker import Chunk, ChunkKind
from telemetry import get_logger

logger = get_logger("retrieval.vector_store")

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STATS_VERSION = 1
_DISTANCES: dict[str, models.Distance] = {
    "cosine": models.Distance.COSINE,
    "dot": models.Distance.DOT,
    "euclid": models.Distance.EUCLID,
}


class VectorStoreError(RuntimeError):
    """Raised on collection misconfiguration or transport failures."""


# --------------------------------------------------------------------------- #
# Sparse BM25 encoding
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class SparseVector:
    indices: list[int]
    values: list[float]

    @property
    def is_empty(self) -> bool:
        return not self.indices


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenisation (numbers and hyphen-free tickers kept)."""
    return [token for token in _TOKEN_RE.findall(text.lower()) if len(token) > 1]


class BM25Encoder:
    """BM25 term-weight encoder with a persisted, stable vocabulary.

    Vocabulary indices are assigned once and never reused, so already-indexed
    sparse vectors remain valid as the corpus grows. Re-ingesting a document
    replaces its term set, keeping document frequencies exact.
    """

    def __init__(
        self,
        stats_path: Path | None = None,
        *,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self._stats_path = stats_path
        self._k1 = k1
        self._b = b
        self._vocab: dict[str, int] = {}
        self._doc_terms: dict[str, list[str]] = {}
        self._doc_lengths: dict[str, int] = {}
        self._next_index = 0
        self._df_cache: dict[str, int] | None = None
        self._loaded = False

    # --------------------------------------------------------------- state
    async def load(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        path = self._stats_path
        if path is None or not path.is_file():
            return
        try:
            payload = json.loads(await asyncio.to_thread(path.read_text, "utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning(
                "could not read BM25 statistics; sparse retrieval starts empty",
                extra={"extra_fields": {"path": str(path), "error": str(exc)}},
            )
            return
        if payload.get("version") != _STATS_VERSION:
            logger.warning("ignoring BM25 statistics with an unknown version")
            return
        self._vocab = {str(term): int(idx) for term, idx in payload.get("vocab", {}).items()}
        self._doc_terms = {
            str(key): [str(term) for term in terms]
            for key, terms in payload.get("doc_terms", {}).items()
        }
        self._doc_lengths = {
            str(key): int(length) for key, length in payload.get("doc_lengths", {}).items()
        }
        self._next_index = int(payload.get("next_index", len(self._vocab)))
        self._df_cache = None

    def upsert_document(self, key: str, text: str) -> bool:
        tokens = tokenize(text)
        terms = sorted(set(tokens))
        unknown = [term for term in terms if term not in self._vocab]
        for term in unknown:
            self._vocab[term] = self._next_index
            self._next_index += 1
        changed = bool(unknown) or self._doc_terms.get(key) != terms
        self._doc_terms[key] = terms
        self._doc_lengths[key] = len(tokens)
        if changed:
            self._df_cache = None
        return changed

    def remove_document(self, key: str) -> bool:
        removed = self._doc_terms.pop(key, None) is not None
        self._doc_lengths.pop(key, None)
        if removed:
            self._df_cache = None
        return removed

    def remove_documents_with_prefix(self, prefix: str) -> int:
        keys = [key for key in self._doc_terms if key.startswith(prefix)]
        for key in keys:
            self.remove_document(key)
        return len(keys)

    @property
    def vocabulary_size(self) -> int:
        return len(self._vocab)

    @property
    def n_documents(self) -> int:
        return len(self._doc_lengths)

    async def persist(self) -> None:
        path = self._stats_path
        if path is None:
            return
        payload = {
            "version": _STATS_VERSION,
            "k1": self._k1,
            "b": self._b,
            "next_index": self._next_index,
            "vocab": self._vocab,
            "doc_terms": self._doc_terms,
            "doc_lengths": self._doc_lengths,
        }
        await asyncio.to_thread(self._write, path, json.dumps(payload))

    @staticmethod
    def _write(path: Path, payload: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(payload, encoding="utf-8")
        os.replace(tmp, path)

    # -------------------------------------------------------------- encode
    def _document_frequency(self) -> dict[str, int]:
        if self._df_cache is None:
            df: Counter[str] = Counter()
            for terms in self._doc_terms.values():
                df.update(terms)
            self._df_cache = dict(df)
        return self._df_cache

    def encode(self, text: str, *, max_terms: int = 256) -> SparseVector:
        tokens = tokenize(text)
        if not tokens or not self._doc_terms:
            return SparseVector([], [])
        frequencies = Counter(tokens)
        df = self._document_frequency()
        n_docs = max(len(self._doc_terms), 1)
        avgdl = max(sum(self._doc_lengths.values()) / n_docs, 1.0)
        doc_len = len(tokens)

        weights: dict[int, float] = {}
        for term, count in frequencies.items():
            index = self._vocab.get(term)
            if index is None:
                continue
            term_df = df.get(term, 0)
            idf = math.log(1.0 + (n_docs - term_df + 0.5) / (term_df + 0.5))
            denominator = count + self._k1 * (1.0 - self._b + self._b * doc_len / avgdl)
            weights[index] = idf * count * (self._k1 + 1.0) / denominator

        if not weights:
            return SparseVector([], [])
        ordered = sorted(weights.items(), key=lambda item: item[1], reverse=True)[:max_terms]
        return SparseVector(
            [index for index, _ in ordered],
            [round(value, 6) for _, value in ordered],
        )


# --------------------------------------------------------------------------- #
# Search results
# --------------------------------------------------------------------------- #
class SearchHit(BaseModel):
    """A retrieved child chunk plus its parent context and citation metadata."""

    model_config = ConfigDict(extra="forbid")

    chunk_id: str
    doc_id: str
    source_file: str
    text: str
    kind: ChunkKind = ChunkKind.TEXT
    page_start: int
    page_end: int
    score: float = 0.0
    retrieval_score: float = 0.0
    rerank_score: float | None = None
    section: str | None = None
    parent_id: str | None = None
    parent_text: str | None = None
    table_markdown: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def page_label(self) -> str:
        if self.page_start == self.page_end:
            return str(self.page_start)
        return f"{self.page_start}-{self.page_end}"

    @property
    def citation_label(self) -> str:
        return f"[{self.source_file}, {self.page_label}]"

    def expanded(self, *, max_chars: int = 8000) -> SearchHit:
        """Return a copy whose text is the parent chunk (small-to-big retrieval)."""
        if not self.parent_text or len(self.parent_text) <= len(self.text):
            return self
        return self.model_copy(update={"text": self.parent_text[:max_chars]})


@runtime_checkable
class VectorIndex(Protocol):
    """Async index contract used by the agent."""

    async def ensure_collection(self, *, recreate: bool = False) -> None: ...

    async def upsert(self, chunks: Sequence[Chunk]) -> int: ...

    async def hybrid_search(
        self,
        query: str,
        *,
        top_k: int,
        doc_ids: Sequence[str] | None = None,
        use_sparse: bool = True,
    ) -> list[SearchHit]: ...

    async def delete_document(self, doc_id: str) -> None: ...

    async def count(self) -> int: ...

    async def health(self) -> bool: ...

    async def aclose(self) -> None: ...


# --------------------------------------------------------------------------- #
# Payload mapping
# --------------------------------------------------------------------------- #
def payload_from_chunk(chunk: Chunk) -> dict[str, Any]:
    return {
        "chunk_id": chunk.chunk_id,
        "doc_id": chunk.doc_id,
        "source_file": chunk.source_file,
        "text": chunk.text,
        "kind": chunk.kind.value,
        "page_start": chunk.page_start,
        "page_end": chunk.page_end,
        "section": chunk.section,
        "parent_id": chunk.parent_id,
        "parent_text": chunk.parent_text,
        "table_markdown": chunk.table_markdown,
        "metadata": chunk.metadata,
    }


def hit_from_payload(payload: dict[str, Any], *, score: float) -> SearchHit:
    kind_value = str(payload.get("kind", ChunkKind.TEXT.value))
    try:
        kind = ChunkKind(kind_value)
    except ValueError:
        kind = ChunkKind.TEXT
    metadata = payload.get("metadata")
    return SearchHit(
        chunk_id=str(payload["chunk_id"]),
        doc_id=str(payload["doc_id"]),
        source_file=str(payload["source_file"]),
        text=str(payload["text"]),
        kind=kind,
        page_start=int(payload.get("page_start", 1)),
        page_end=int(payload.get("page_end", payload.get("page_start", 1))),
        score=float(score),
        retrieval_score=float(score),
        section=payload.get("section") or None,
        parent_id=payload.get("parent_id") or None,
        parent_text=payload.get("parent_text") or None,
        table_markdown=payload.get("table_markdown") or None,
        metadata=metadata if isinstance(metadata, dict) else {},
    )


def _point_id(chunk_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))


def _build_filter(doc_ids: Sequence[str] | None) -> models.Filter | None:
    if not doc_ids:
        return None
    return models.Filter(
        must=[
            models.FieldCondition(
                key="doc_id",
                match=models.MatchAny(any=list(dict.fromkeys(doc_ids))),
            )
        ]
    )


def _cosine(left: Sequence[float], right: Sequence[float]) -> float:
    dot = sum(a * b for a, b in zip(left, right, strict=False))
    norm_left = math.sqrt(sum(value * value for value in left))
    norm_right = math.sqrt(sum(value * value for value in right))
    if norm_left == 0.0 or norm_right == 0.0:
        return 0.0
    return dot / (norm_left * norm_right)


def _rrf_merge(
    ranked_lists: Sequence[Sequence[tuple[str, SearchHit]]],
    *,
    k: int,
    limit: int,
) -> list[SearchHit]:
    """Client-side reciprocal rank fusion used when the server lacks the Query API."""
    scores: dict[str, float] = {}
    hits: dict[str, SearchHit] = {}
    for ranked in ranked_lists:
        for rank, (chunk_id, hit) in enumerate(ranked):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + rank + 1)
            hits.setdefault(chunk_id, hit)
    ordered = sorted(scores.items(), key=lambda item: item[1], reverse=True)[:limit]
    return [
        hits[chunk_id].model_copy(
            update={"score": round(score, 6), "retrieval_score": round(score, 6)}
        )
        for chunk_id, score in ordered
    ]


# --------------------------------------------------------------------------- #
# Qdrant implementation
# --------------------------------------------------------------------------- #
class QdrantVectorIndex:
    """Async Qdrant index with dense + sparse hybrid search."""

    def __init__(self, settings: Settings, embedder: TextEmbedder) -> None:
        self._settings = settings
        self._cfg: QdrantSettings = settings.qdrant
        self._retrieval: RetrievalSettings = settings.retrieval
        self._embedder = embedder
        api_key = self._cfg.api_key.get_secret_value() if self._cfg.api_key else None
        if self._cfg.mode == "memory":
            self._client = AsyncQdrantClient(location=":memory:")
            self._bm25 = BM25Encoder()
        else:
            self._client = AsyncQdrantClient(
                url=self._cfg.url,
                api_key=api_key,
                timeout=max(1, round(self._cfg.timeout_s)),
            )
            self._bm25 = BM25Encoder(settings.paths.bm25_stats_path)
        self._ready = False
        self._lock = asyncio.Lock()

    # ----------------------------------------------------------- lifecycle
    async def ensure_collection(self, *, recreate: bool = False) -> None:
        async with self._lock:
            if self._ready and not recreate:
                return
            await self._bm25.load()
            exists = await self._client.collection_exists(self._cfg.collection_name)
            if exists and recreate:
                await self._client.delete_collection(self._cfg.collection_name)
                exists = False
            if not exists:
                await self._client.create_collection(
                    collection_name=self._cfg.collection_name,
                    vectors_config={
                        self._cfg.dense_vector_name: models.VectorParams(
                            size=self._embedder.dimension,
                            distance=_DISTANCES[self._cfg.distance],
                        )
                    },
                    sparse_vectors_config={
                        self._cfg.sparse_vector_name: models.SparseVectorParams()
                    },
                )
                logger.info(
                    "created Qdrant collection",
                    extra={
                        "extra_fields": {
                            "collection": self._cfg.collection_name,
                            "dimension": self._embedder.dimension,
                        }
                    },
                )
            else:
                await self._validate_dimension()
            await self._ensure_payload_indexes()
            self._ready = True

    async def _validate_dimension(self) -> None:
        info = await self._client.get_collection(self._cfg.collection_name)
        vectors = info.config.params.vectors
        size: int | None = None
        if isinstance(vectors, dict):
            params = vectors.get(self._cfg.dense_vector_name)
            size = int(params.size) if params is not None else None
        if size is not None and size != self._embedder.dimension:
            msg = (
                f"collection {self._cfg.collection_name!r} stores {size}-dim vectors but the "
                f"embedder produces {self._embedder.dimension}-dim vectors; re-ingest with "
                "the same model or recreate the collection"
            )
            raise VectorStoreError(msg)

    async def _ensure_payload_indexes(self) -> None:
        for field_name in ("doc_id", "source_file"):
            try:
                await self._client.create_payload_index(
                    collection_name=self._cfg.collection_name,
                    field_name=field_name,
                    field_schema=models.PayloadSchemaType.KEYWORD,
                    wait=True,
                )
            except Exception:  # index may already exist; not fatal
                logger.debug(
                    "payload index already present",
                    extra={"extra_fields": {"field": field_name}},
                )
                continue

    # --------------------------------------------------------------- write
    async def upsert(self, chunks: Sequence[Chunk]) -> int:
        if not chunks:
            return 0
        await self.ensure_collection()
        async with self._lock:
            changed = False
            for chunk in chunks:
                changed = self._bm25.upsert_document(chunk.chunk_id, chunk.text) or changed
            if changed:
                await self._bm25.persist()

            vectors = await self._embedder.embed_documents([chunk.text for chunk in chunks])
            points: list[models.PointStruct] = []
            for chunk, dense in zip(chunks, vectors, strict=True):
                sparse = self._bm25.encode(chunk.text)
                vector: dict[str, Any] = {
                    self._cfg.dense_vector_name: [float(value) for value in dense]
                }
                if sparse.indices:
                    vector[self._cfg.sparse_vector_name] = models.SparseVector(
                        indices=sparse.indices, values=sparse.values
                    )
                points.append(
                    models.PointStruct(
                        id=_point_id(chunk.chunk_id),
                        vector=vector,
                        payload=payload_from_chunk(chunk),
                    )
                )
            for start in range(0, len(points), 128):
                await self._client.upsert(
                    collection_name=self._cfg.collection_name,
                    points=points[start : start + 128],
                    wait=True,
                )
        return len(chunks)

    async def delete_document(self, doc_id: str) -> None:
        await self.ensure_collection()
        await self._client.delete(
            collection_name=self._cfg.collection_name,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="doc_id", match=models.MatchValue(value=doc_id)
                        )
                    ]
                )
            ),
            wait=True,
        )
        if self._bm25.remove_documents_with_prefix(f"{doc_id}:"):
            await self._bm25.persist()

    # ---------------------------------------------------------------- read
    async def hybrid_search(
        self,
        query: str,
        *,
        top_k: int,
        doc_ids: Sequence[str] | None = None,
        use_sparse: bool = True,
    ) -> list[SearchHit]:
        await self.ensure_collection()
        dense = await self._embedder.embed_query(query)
        sparse = self._bm25.encode(query) if use_sparse else SparseVector([], [])
        query_filter = _build_filter(doc_ids)

        if sparse.indices:
            try:
                response = await self._client.query_points(
                    collection_name=self._cfg.collection_name,
                    prefetch=[
                        models.Prefetch(
                            query=[float(value) for value in dense],
                            using=self._cfg.dense_vector_name,
                            limit=self._retrieval.top_k_dense,
                            filter=query_filter,
                        ),
                        models.Prefetch(
                            query=models.SparseVector(
                                indices=sparse.indices, values=sparse.values
                            ),
                            using=self._cfg.sparse_vector_name,
                            limit=self._retrieval.top_k_sparse,
                            filter=query_filter,
                        ),
                    ],
                    query=models.FusionQuery(fusion=models.Fusion.RRF),
                    limit=top_k,
                    query_filter=query_filter,
                    with_payload=True,
                )
                return [
                    hit_from_payload(point.payload or {}, score=point.score)
                    for point in response.points
                    if point.payload
                ]
            except Exception as exc:
                logger.warning(
                    "server-side fusion unavailable, using client-side RRF",
                    extra={"extra_fields": {"error": str(exc)}},
                )

        dense_hits = await self._search_dense(
            dense, limit=self._retrieval.top_k_dense, flt=query_filter
        )
        if not sparse.indices:
            return dense_hits[:top_k]
        sparse_hits = await self._search_sparse(
            sparse, limit=self._retrieval.top_k_sparse, flt=query_filter
        )
        merged = _rrf_merge(
            [
                [(hit.chunk_id, hit) for hit in dense_hits],
                [(hit.chunk_id, hit) for hit in sparse_hits],
            ],
            k=self._retrieval.rrf_k,
            limit=top_k,
        )
        return merged

    async def _search_dense(
        self,
        vector: Sequence[float],
        *,
        limit: int,
        flt: models.Filter | None,
    ) -> list[SearchHit]:
        response = await self._client.query_points(
            collection_name=self._cfg.collection_name,
            query=[float(value) for value in vector],
            using=self._cfg.dense_vector_name,
            limit=limit,
            query_filter=flt,
            with_payload=True,
        )
        hits = [
            hit_from_payload(point.payload or {}, score=point.score)
            for point in response.points
            if point.payload
        ]
        threshold = self._retrieval.score_threshold
        if threshold is not None:
            hits = [hit for hit in hits if hit.score >= threshold]
        return hits

    async def _search_sparse(
        self,
        sparse: SparseVector,
        *,
        limit: int,
        flt: models.Filter | None,
    ) -> list[SearchHit]:
        response = await self._client.query_points(
            collection_name=self._cfg.collection_name,
            query=models.SparseVector(indices=sparse.indices, values=sparse.values),
            using=self._cfg.sparse_vector_name,
            limit=limit,
            query_filter=flt,
            with_payload=True,
        )
        return [
            hit_from_payload(point.payload or {}, score=point.score)
            for point in response.points
            if point.payload
        ]

    async def count(self) -> int:
        await self.ensure_collection()
        result = await self._client.count(self._cfg.collection_name, exact=True)
        return int(result.count)

    async def health(self) -> bool:
        try:
            return await self._client.collection_exists(self._cfg.collection_name)
        except Exception:
            return False

    async def aclose(self) -> None:
        await self._client.close()


# --------------------------------------------------------------------------- #
# Local implementation (tests, demos, CI)
# --------------------------------------------------------------------------- #
@dataclass(slots=True)
class _Row:
    chunk: Chunk
    dense: list[float]
    sparse: SparseVector


class InMemoryVectorIndex:
    """Dense + BM25 hybrid index held in process memory."""

    def __init__(self, settings: Settings, embedder: TextEmbedder) -> None:
        self._settings = settings
        self._embedder = embedder
        self._bm25 = BM25Encoder()
        self._rows: dict[str, _Row] = {}
        self._lock = asyncio.Lock()

    async def ensure_collection(self, *, recreate: bool = False) -> None:
        if recreate:
            async with self._lock:
                self._rows.clear()
                self._bm25 = BM25Encoder()

    async def upsert(self, chunks: Sequence[Chunk]) -> int:
        if not chunks:
            return 0
        vectors = await self._embedder.embed_documents([chunk.text for chunk in chunks])
        async with self._lock:
            for chunk, dense in zip(chunks, vectors, strict=True):
                self._bm25.upsert_document(chunk.chunk_id, chunk.text)
                self._rows[chunk.chunk_id] = _Row(
                    chunk=chunk,
                    dense=[float(value) for value in dense],
                    sparse=self._bm25.encode(chunk.text),
                )
        return len(chunks)

    async def delete_document(self, doc_id: str) -> None:
        async with self._lock:
            for chunk_id in [key for key, row in self._rows.items() if row.chunk.doc_id == doc_id]:
                self._rows.pop(chunk_id, None)
                self._bm25.remove_document(chunk_id)

    async def hybrid_search(
        self,
        query: str,
        *,
        top_k: int,
        doc_ids: Sequence[str] | None = None,
        use_sparse: bool = True,
    ) -> list[SearchHit]:
        allowed = set(doc_ids) if doc_ids else None
        rows = [
            row
            for row in self._rows.values()
            if allowed is None or row.chunk.doc_id in allowed
        ]
        if not rows:
            return []
        dense_query = await self._embedder.embed_query(query)
        sparse_query = self._bm25.encode(query) if use_sparse else SparseVector([], [])
        sparse_weights = dict(zip(sparse_query.indices, sparse_query.values, strict=True))

        dense_ranked = sorted(
            ((row, _cosine(dense_query, row.dense)) for row in rows),
            key=lambda item: item[1],
            reverse=True,
        )[: self._settings.retrieval.top_k_dense]

        def to_hit(row: _Row, score: float) -> SearchHit:
            return hit_from_payload(payload_from_chunk(row.chunk), score=score)

        ranked_lists: list[list[tuple[str, SearchHit]]] = [
            [(row.chunk.chunk_id, to_hit(row, score)) for row, score in dense_ranked]
        ]
        if sparse_weights:
            sparse_ranked = sorted(
                [
                    (
                        row,
                        sum(
                            sparse_weights.get(index, 0.0) * value
                            for index, value in zip(
                                row.sparse.indices, row.sparse.values, strict=True
                            )
                        ),
                    )
                    for row in rows
                ],
                key=lambda item: item[1],
                reverse=True,
            )[: self._settings.retrieval.top_k_sparse]
            ranked_lists.append(
                [
                    (row.chunk.chunk_id, to_hit(row, score))
                    for row, score in sparse_ranked
                    if score > 0
                ]
            )
        if len(ranked_lists) == 1:
            return [hit for _id, hit in ranked_lists[0]][:top_k]
        return _rrf_merge(ranked_lists, k=self._settings.retrieval.rrf_k, limit=top_k)

    async def count(self) -> int:
        return len(self._rows)

    async def health(self) -> bool:
        return True

    async def aclose(self) -> None:
        return None


def build_index(settings: Settings, embedder: TextEmbedder) -> VectorIndex:
    """Build the configured index (server-backed Qdrant or in-process memory)."""
    if settings.qdrant.mode == "memory":
        return InMemoryVectorIndex(settings, embedder)
    return QdrantVectorIndex(settings, embedder)
