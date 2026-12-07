"""Document ingestion: layout-aware parsing and parent/child chunking."""

from __future__ import annotations

from ingestion.chunker import (
    Chunk,
    ChunkerResult,
    ChunkingError,
    ChunkKind,
    DocumentChunker,
    EmptyDocumentError,
)
from ingestion.parser import (
    DoclingParser,
    DocumentParser,
    PageContent,
    ParsedDocument,
    ParseError,
    ParserUnavailableError,
    PdfPlumberParser,
    TableBlock,
    build_parser,
)

__all__ = [
    "Chunk",
    "ChunkKind",
    "ChunkerResult",
    "ChunkingError",
    "DoclingParser",
    "DocumentChunker",
    "DocumentParser",
    "EmptyDocumentError",
    "PageContent",
    "ParseError",
    "ParsedDocument",
    "ParserUnavailableError",
    "PdfPlumberParser",
    "TableBlock",
    "build_parser",
]
