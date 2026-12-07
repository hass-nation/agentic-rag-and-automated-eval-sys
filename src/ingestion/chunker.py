"""Semantic parent/child chunking that preserves Markdown tables.

The chunker is parser-agnostic: it consumes :class:`ParsedDocument` pages,
tracks headings to build a section path, keeps tables atomic, and produces

* **parent** chunks (~``parent_target_tokens``) used as expanded context, and
* **child** chunks (~``child_target_tokens``, overlapping) that are embedded and
  searched.

Child chunks carry their parent text so retrieval can do small-to-big context
expansion without a second lookup, while citations stay at child granularity.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from config import ChunkingSettings, Settings
from embeddings import TextEmbedder
from ingestion.parser import ParsedDocument, TableBlock
from telemetry import get_logger

logger = get_logger("ingestion.chunker")

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_PLACEHOLDER_RE = re.compile(r"^\[\[table:(\d+)\]\]$")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?;:])\s+(?=[A-Z0-9(\"'\[])")


class ChunkingError(RuntimeError):
    """Raised when a document cannot be chunked."""


class EmptyDocumentError(ChunkingError):
    """Raised when a document has no extractable text (e.g. un-OCR'd scan)."""


class ChunkKind(StrEnum):
    PARENT = "parent"
    TEXT = "text"
    TABLE = "table"


class Chunk(BaseModel):
    """A retrievable unit with citation metadata."""

    model_config = ConfigDict(extra="forbid")

    chunk_id: str
    doc_id: str
    source_file: str
    text: str
    kind: ChunkKind
    page_start: int
    page_end: int
    token_count: int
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


@dataclass(frozen=True, slots=True)
class ChunkerResult:
    """Parents and children produced for one document."""

    document: ParsedDocument
    parents: list[Chunk]
    children: list[Chunk]

    @property
    def n_parents(self) -> int:
        return len(self.parents)

    @property
    def n_children(self) -> int:
        return len(self.children)

    @property
    def n_tables(self) -> int:
        return sum(1 for chunk in self.children if chunk.kind is ChunkKind.TABLE)


@dataclass(slots=True)
class _Atom:
    """Smallest indivisible unit: a sentence, a heading or a table."""

    text: str
    page: int
    section: str | None
    tokens: int
    is_heading: bool = False
    kind: ChunkKind = ChunkKind.TEXT
    table_markdown: str | None = None
    table_index: int | None = None
    caption: str | None = None


@dataclass(slots=True)
class _Group:
    """Draft parent chunk."""

    atoms: list[_Atom] = field(default_factory=list)

    @property
    def text(self) -> str:
        return "\n\n".join(atom.text for atom in self.atoms if atom.text.strip())

    @property
    def tokens(self) -> int:
        return sum(atom.tokens for atom in self.atoms)

    @property
    def page_start(self) -> int:
        return min((atom.page for atom in self.atoms), default=1)

    @property
    def page_end(self) -> int:
        return max((atom.page for atom in self.atoms), default=1)

    @property
    def section(self) -> str | None:
        for atom in self.atoms:
            if atom.section:
                return atom.section
        return None


def _cosine(left: list[float], right: list[float]) -> float:
    dot = sum(a * b for a, b in zip(left, right, strict=False))
    norm_left = math.sqrt(sum(value * value for value in left))
    norm_right = math.sqrt(sum(value * value for value in right))
    if norm_left == 0.0 or norm_right == 0.0:
        return 0.0
    return dot / (norm_left * norm_right)


class DocumentChunker:
    """Heading-aware, table-preserving parent/child chunker."""

    def __init__(self, settings: Settings, embedder: TextEmbedder | None = None) -> None:
        self._cfg: ChunkingSettings = settings.chunking
        self._embedder = embedder

    # ------------------------------------------------------------------ API
    async def chunk(self, document: ParsedDocument) -> ChunkerResult:
        atoms = self._build_atoms(document)
        if not atoms:
            msg = (
                f"no extractable text in {document.source_file}; "
                "enable OCR (parsing.do_ocr=true) for scanned PDFs"
            )
            raise EmptyDocumentError(msg)

        groups = self._build_groups(atoms)
        parents: list[Chunk] = []
        children: list[Chunk] = []
        for group in groups:
            parent_id = f"{document.doc_id}:p{len(parents):05d}"
            parent_text = group.text
            parents.append(
                Chunk(
                    chunk_id=parent_id,
                    doc_id=document.doc_id,
                    source_file=document.source_file,
                    text=parent_text,
                    kind=ChunkKind.PARENT,
                    page_start=group.page_start,
                    page_end=group.page_end,
                    token_count=group.tokens,
                    section=group.section,
                )
            )
            children.extend(
                await self._build_children(
                    document=document,
                    group=group,
                    parent_id=parent_id,
                    parent_text=parent_text[: self._cfg.max_parent_chars],
                    offset=len(children),
                )
            )

        if not children:
            msg = f"chunking produced no children for {document.source_file}"
            raise ChunkingError(msg)
        return ChunkerResult(document=document, parents=parents, children=children)

    # -------------------------------------------------------------- atoms
    def _build_atoms(self, document: ParsedDocument) -> list[_Atom]:
        atoms: list[_Atom] = []
        headings: list[tuple[int, str]] = []
        for page in document.pages:
            tables: dict[int, TableBlock] = {table.index: table for table in page.tables}
            section = self._section_path(headings)
            for block in self._split_blocks(page.text):
                placeholder = _PLACEHOLDER_RE.match(block)
                if placeholder:
                    table = tables.get(int(placeholder.group(1)))
                    if table is None:
                        continue
                    body = table.markdown
                    text = f"{table.caption}\n{body}" if table.caption else body
                    atoms.append(
                        _Atom(
                            text=text,
                            page=page.page_number,
                            section=section,
                            tokens=self._tokens(text),
                            kind=ChunkKind.TABLE,
                            table_markdown=body,
                            table_index=table.index,
                            caption=table.caption,
                        )
                    )
                    continue

                heading = _HEADING_RE.match(block)
                if heading:
                    depth = len(heading.group(1))
                    title = heading.group(2).strip()
                    headings = [item for item in headings if item[0] < depth]
                    headings.append((depth, title))
                    section = self._section_path(headings)
                    atoms.append(
                        _Atom(
                            text=block,
                            page=page.page_number,
                            section=section,
                            tokens=self._tokens(block),
                            is_heading=True,
                        )
                    )
                    continue

                for sentence in self._split_sentences(block):
                    atoms.append(
                        _Atom(
                            text=sentence,
                            page=page.page_number,
                            section=section,
                            tokens=self._tokens(sentence),
                        )
                    )
        return atoms

    def _split_blocks(self, text: str) -> list[str]:
        blocks: list[str] = []
        for raw_block in re.split(r"\n\s*\n", text):
            block = raw_block.strip()
            if not block:
                continue
            # Docling sometimes emits headings and paragraphs in one block.
            if "\n" in block and any(_HEADING_RE.match(line) for line in block.splitlines()):
                blocks.extend(line.strip() for line in block.splitlines() if line.strip())
            else:
                blocks.append(block)
        return blocks

    def _split_sentences(self, block: str) -> list[str]:
        sentences: list[str] = []
        for line in block.splitlines():
            line = line.strip()
            if not line:
                continue
            parts = _SENTENCE_SPLIT_RE.split(line)
            sentences.extend(part for part in parts if part)
        if not sentences:
            return [block.strip()] if block.strip() else []
        # Re-attach orphaned fragments that are implausibly short to stand alone.
        merged: list[str] = []
        for sentence in sentences:
            if merged and len(sentence) < 12:
                merged[-1] = f"{merged[-1]} {sentence}"
            else:
                merged.append(sentence)
        return merged

    @staticmethod
    def _section_path(headings: list[tuple[int, str]]) -> str | None:
        if not headings:
            return None
        return " > ".join(title for _depth, title in headings)

    # ------------------------------------------------------------- groups
    def _build_groups(self, atoms: list[_Atom]) -> list[_Group]:
        groups: list[_Group] = []
        current = _Group()
        heading_threshold = max(int(self._cfg.parent_target_tokens * 0.35), 1)

        for atom in atoms:
            starts_section = atom.is_heading and current.tokens >= heading_threshold
            starts_table = (
                atom.kind is ChunkKind.TABLE and self._cfg.respect_tables and bool(current.atoms)
            )
            overflows = current.tokens + atom.tokens > self._cfg.parent_target_tokens
            if current.atoms and (starts_section or starts_table or overflows):
                groups.append(current)
                current = _Group()
            current.atoms.append(atom)

        if current.atoms:
            groups.append(current)
        return groups

    # ----------------------------------------------------------- children
    async def _build_children(
        self,
        *,
        document: ParsedDocument,
        group: _Group,
        parent_id: str,
        parent_text: str,
        offset: int,
    ) -> list[Chunk]:
        children: list[Chunk] = []
        text_run: list[_Atom] = []

        async def flush_text_run() -> None:
            if not text_run:
                return
            windows = await self._pack_windows(text_run)
            for window in windows:
                children.append(
                    self._make_child(
                        document=document,
                        atoms=window,
                        parent_id=parent_id,
                        parent_text=parent_text,
                        index=offset + len(children),
                        kind=ChunkKind.TEXT,
                    )
                )
            text_run.clear()

        for atom in group.atoms:
            if atom.kind is ChunkKind.TABLE:
                await flush_text_run()
                children.append(
                    self._make_child(
                        document=document,
                        atoms=[atom],
                        parent_id=parent_id,
                        parent_text=parent_text,
                        index=offset + len(children),
                        kind=ChunkKind.TABLE,
                    )
                )
            else:
                text_run.append(atom)
        await flush_text_run()
        return children

    def _make_child(
        self,
        *,
        document: ParsedDocument,
        atoms: list[_Atom],
        parent_id: str,
        parent_text: str,
        index: int,
        kind: ChunkKind,
    ) -> Chunk:
        if kind is ChunkKind.TABLE:
            text = atoms[0].text
            table_markdown = atoms[0].table_markdown
            metadata: dict[str, Any] = {
                "table_index": atoms[0].table_index,
                "caption": atoms[0].caption,
            }
        else:
            text = " ".join(atom.text for atom in atoms if atom.text.strip())
            table_markdown = None
            metadata = {"n_atoms": len(atoms)}
        return Chunk(
            chunk_id=f"{document.doc_id}:c{index:05d}",
            doc_id=document.doc_id,
            source_file=document.source_file,
            text=text.strip(),
            kind=kind,
            page_start=min(atom.page for atom in atoms),
            page_end=max(atom.page for atom in atoms),
            token_count=self._tokens(text),
            section=next((atom.section for atom in atoms if atom.section), None),
            parent_id=parent_id,
            parent_text=parent_text or None,
            table_markdown=table_markdown,
            metadata=metadata,
        )

    async def _pack_windows(self, atoms: list[_Atom]) -> list[list[_Atom]]:
        boundaries = await self._semantic_boundaries(atoms)
        target = self._cfg.child_target_tokens
        overlap = self._cfg.child_overlap_tokens
        windows: list[list[_Atom]] = []
        current: list[_Atom] = []
        current_tokens = 0

        for index, atom in enumerate(atoms):
            forced = index > 0 and boundaries[index - 1]
            at_capacity = current and current_tokens + atom.tokens > target
            if current and (forced or at_capacity):
                windows.append(current)
                current = self._overlap_tail(current, overlap)
                current_tokens = sum(item.tokens for item in current)
                if current and current_tokens + atom.tokens > target:
                    current, current_tokens = [], 0
            current.append(atom)
            current_tokens += atom.tokens

        if current:
            windows.append(current)
        return self._merge_small_tail(windows)

    def _merge_small_tail(self, windows: list[list[_Atom]]) -> list[list[_Atom]]:
        if len(windows) < 2:
            return windows
        tail_tokens = sum(atom.tokens for atom in windows[-1])
        if tail_tokens >= self._cfg.min_child_tokens:
            return windows
        previous_tokens = sum(atom.tokens for atom in windows[-2])
        if previous_tokens + tail_tokens > int(self._cfg.child_target_tokens * 1.6):
            return windows
        merged = windows[-2] + windows[-1]
        return [*windows[:-2], merged]

    @staticmethod
    def _overlap_tail(atoms: list[_Atom], max_tokens: int) -> list[_Atom]:
        if max_tokens <= 0:
            return []
        tail: list[_Atom] = []
        total = 0
        for atom in reversed(atoms[:-1]):  # never return the whole window
            if total + atom.tokens > max_tokens:
                break
            tail.insert(0, atom)
            total += atom.tokens
        return tail

    async def _semantic_boundaries(self, atoms: list[_Atom]) -> list[bool]:
        """Force a split where adjacent sentence similarity dips below the threshold."""
        count = len(atoms)
        if count < 3 or not self._cfg.semantic_boundaries or self._embedder is None:
            return [False] * count
        try:
            vectors = await self._embedder.embed_documents([atom.text for atom in atoms])
        except Exception as exc:  # pragma: no cover - model/runtime failures
            logger.warning(
                "semantic chunking unavailable, falling back to size-based boundaries",
                extra={"extra_fields": {"error": str(exc)}},
            )
            return [False] * count
        return [
            _cosine(vectors[index], vectors[index + 1]) < self._cfg.semantic_threshold
            for index in range(count - 1)
        ] + [False]

    # ------------------------------------------------------------ helpers
    def _tokens(self, text: str) -> int:
        return max(1, math.ceil(len(text) / self._cfg.chars_per_token))
