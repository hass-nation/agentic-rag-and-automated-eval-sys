"""Layout-aware PDF parsing with table extraction.

Two backends share one document model:

* ``docling`` - layout model, reading order across multi-column pages,
  TableFormer table structure. Preferred for SEC filings. Requires the
  ``docling`` extra.
* ``pdfplumber`` - dependency-light fallback that keeps column layout via
  ``extract_text(layout=True)`` and removes table regions from the text before
  re-inserting them as Markdown.

Tables are stored on :class:`PageContent` and referenced from the page text by
``[[table:N]]`` placeholders so the chunker can preserve reading order while
keeping tables atomic.
"""

from __future__ import annotations

import contextlib
import hashlib
import re
import threading
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field

from config import ParsingSettings, Settings
from telemetry import get_logger

logger = get_logger("ingestion.parser")

DOC_ID_LENGTH = 12
_SLUG_RE = re.compile(r"[^a-z0-9]+")


class ParseError(RuntimeError):
    """Raised when a document cannot be parsed."""


class ParserUnavailableError(ParseError):
    """Raised when the configured parser backend is not installed."""


class TableBlock(BaseModel):
    """A table extracted from a page, normalised to Markdown."""

    model_config = ConfigDict(extra="forbid")

    index: int
    markdown: str
    page_number: int
    caption: str | None = None

    @property
    def n_rows(self) -> int:
        rows = [line for line in self.markdown.splitlines() if line.strip().startswith("|")]
        return max(len(rows) - 2, 0)


class PageContent(BaseModel):
    """Text and tables for a single PDF page (1-based page numbers)."""

    model_config = ConfigDict(extra="forbid")

    page_number: int
    text: str = ""
    tables: list[TableBlock] = Field(default_factory=list)

    @property
    def is_empty(self) -> bool:
        return not self.text.strip() and not self.tables


class ParsedDocument(BaseModel):
    """Parser-agnostic document representation."""

    model_config = ConfigDict(extra="forbid")

    doc_id: str
    source_file: str
    source_path: str
    parser: str
    pages: list[PageContent]
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def n_pages(self) -> int:
        return len(self.pages)

    @property
    def n_tables(self) -> int:
        return sum(len(page.tables) for page in self.pages)

    @property
    def empty_pages(self) -> list[int]:
        return [page.page_number for page in self.pages if page.is_empty]

    def page_text(self, page_number: int) -> str:
        for page in self.pages:
            if page.page_number == page_number:
                return page.text
        return ""

    def full_text(self, *, max_chars: int | None = None) -> str:
        chunks: list[str] = []
        total = 0
        for page in self.pages:
            chunks.append(page.text)
            if page.tables:
                chunks.extend(table.markdown for table in page.tables)
            total += len(chunks[-1])
            if max_chars is not None and total >= max_chars:
                break
        text = "\n\n".join(chunks)
        return text[:max_chars] if max_chars is not None else text


@runtime_checkable
class DocumentParser(Protocol):
    """Synchronous parser interface; callers run it in a worker thread."""

    name: str

    def parse(self, path: Path, *, doc_id: str | None = None) -> ParsedDocument: ...


def slugify(value: str, *, max_length: int = 40) -> str:
    slug = _SLUG_RE.sub("-", value.lower()).strip("-")
    return (slug or "document")[:max_length].strip("-")


def derive_doc_id(source_file: str, text: str) -> str:
    """Content-derived, stable id so re-ingesting a file is idempotent."""
    digest = hashlib.sha256(f"{source_file}\x00{text}".encode()).hexdigest()[:DOC_ID_LENGTH]
    return f"{slugify(Path(source_file).stem)}-{digest}"


def rows_to_markdown(rows: list[list[str | None]]) -> str:
    """Convert extracted table rows into a GitHub-flavoured Markdown table."""
    cleaned: list[list[str]] = []
    for row in rows:
        cells = [(cell or "").replace("\n", " ").replace("|", r"\|").strip() for cell in row]
        if any(cells):
            cleaned.append(cells)
    if not cleaned:
        return ""
    width = max(len(row) for row in cleaned)
    padded = [row + [""] * (width - len(row)) for row in cleaned]
    header, *body = padded
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(["---"] * width) + " |",
    ]
    lines.extend("| " + " | ".join(row) + " |" for row in body)
    return "\n".join(lines)


def _page_placeholders(tables: list[TableBlock]) -> str:
    if not tables:
        return ""
    return "\n\n" + "\n\n".join(f"[[table:{table.index}]]" for table in tables)


class PdfPlumberParser:
    """Dependency-light parser that preserves column layout and simple tables."""

    name = "pdfplumber"

    def __init__(self, settings: ParsingSettings) -> None:
        self._settings = settings

    def parse(self, path: Path, *, doc_id: str | None = None) -> ParsedDocument:
        try:
            import pdfplumber
        except ImportError as exc:  # pragma: no cover - base dependency
            msg = "pdfplumber is not installed: pip install pdfplumber"
            raise ParserUnavailableError(msg) from exc

        resolved = path.expanduser().resolve()
        if not resolved.is_file():
            msg = f"document not found: {resolved}"
            raise ParseError(msg)

        pages: list[PageContent] = []
        try:
            with pdfplumber.open(resolved) as pdf:
                selected = pdf.pages[: self._settings.max_pages]
                for page_number, page in enumerate(selected, start=1):
                    tables, text = self._extract_page(page, page_number)
                    pages.append(
                        PageContent(
                            page_number=page_number,
                            text=text.strip() + _page_placeholders(tables),
                            tables=tables,
                        )
                    )
        except ParseError:
            raise
        except Exception as exc:  # pragma: no cover - pdfminer failures
            msg = f"failed to parse {resolved.name}: {exc}"
            raise ParseError(msg) from exc

        if not pages:
            msg = f"{resolved.name} contains no pages"
            raise ParseError(msg)

        full_text = "\n".join(page.text for page in pages)
        return ParsedDocument(
            doc_id=doc_id or derive_doc_id(resolved.name, full_text),
            source_file=resolved.name,
            source_path=str(resolved),
            parser=self.name,
            pages=pages,
            metadata={
                "n_tables": sum(len(page.tables) for page in pages),
                "empty_pages": [page.page_number for page in pages if page.is_empty],
            },
        )

    def _extract_page(self, page: Any, page_number: int) -> tuple[list[TableBlock], str]:
        tables: list[TableBlock] = []
        text_page = page
        if self._settings.do_table_structure:
            try:
                found = list(page.find_tables())
            except Exception:  # pragma: no cover - malformed pages
                found = []
            for index, table in enumerate(found):
                try:
                    rows = table.extract()
                except Exception:  # pragma: no cover - malformed tables
                    logger.debug("skipping a malformed table", exc_info=True)
                    continue
                markdown = rows_to_markdown(
                    [[str(cell) if cell else "" for cell in row] for row in rows]
                )
                if not markdown:
                    continue
                tables.append(
                    TableBlock(
                        index=index,
                        markdown=markdown,
                        page_number=page_number,
                        caption=None,
                    )
                )
                with contextlib.suppress(Exception):  # malformed bbox
                    text_page = text_page.outside_bbox(table.bbox)
        try:
            text = text_page.extract_text(layout=True, x_tolerance=2, y_tolerance=3) or ""
        except Exception:  # pragma: no cover - pdfminer failures
            text = ""
        if not text.strip():
            logger.warning("page has no extractable text; OCR may be required",
                           extra={"extra_fields": {"page": page_number}})
        return tables, text


class DoclingParser:
    """Layout-aware parser backed by Docling (lazy import, thread-safe reuse)."""

    name = "docling"

    def __init__(self, settings: ParsingSettings) -> None:
        self._settings = settings
        self._converter: Any | None = None
        self._lock = threading.Lock()

    def parse(self, path: Path, *, doc_id: str | None = None) -> ParsedDocument:
        try:
            from docling.datamodel.base_models import ConversionStatus
            from docling_core.types import doc as docling_doc
        except ImportError as exc:  # pragma: no cover - optional extra
            msg = (
                "parsing.backend=docling requires the docling extra: "
                "pip install 'fin-doc-intel[docling]'"
            )
            raise ParserUnavailableError(msg) from exc

        resolved = path.expanduser().resolve()
        if not resolved.is_file():
            msg = f"document not found: {resolved}"
            raise ParseError(msg)

        converter = self._build_converter()
        try:
            # Docling validates page_range as (int, int); omitting it converts all pages.
            if self._settings.max_pages is not None:
                result = converter.convert(
                    resolved, page_range=(1, self._settings.max_pages)
                )
            else:
                result = converter.convert(resolved)
        except Exception as exc:  # pragma: no cover - docling pipeline failures
            msg = f"docling failed to convert {resolved.name}: {exc}"
            raise ParseError(msg) from exc

        status = getattr(result, "status", None)
        if status not in {ConversionStatus.SUCCESS, ConversionStatus.PARTIAL_SUCCESS}:
            msg = f"docling returned status {status} for {resolved.name}"
            raise ParseError(msg)

        document = result.document
        page_text: dict[int, list[str]] = {}
        tables_by_page: dict[int, list[TableBlock]] = {}

        # docling-core re-exports TableItem without declaring it in __all__, so it is
        # resolved dynamically: a static import is invisible to strict mypy.
        table_item_type = getattr(docling_doc, "TableItem", None)

        for item, _level in document.iterate_items():
            page_number = self._page_number(item) or 1
            text_lines = page_text.setdefault(page_number, [])
            if table_item_type is not None and isinstance(item, table_item_type):
                markdown = self._table_markdown(item, document)
                if not markdown.strip():
                    continue
                page_tables = tables_by_page.setdefault(page_number, [])
                table = TableBlock(
                    index=len(page_tables),
                    markdown=markdown,
                    page_number=page_number,
                    caption=self._caption(item, document),
                )
                page_tables.append(table)
                text_lines.append(f"[[table:{table.index}]]")
                continue
            text = str(getattr(item, "text", "") or "").strip()
            if not text:
                continue
            label = str(getattr(item, "label", "") or "")
            if label in {"title", "section_header"}:
                depth = 1 if label == "title" else 2
                text_lines.append(f"{'#' * depth} {text}")
            else:
                text_lines.append(text)

        pages: list[PageContent] = []
        for page_number in sorted(set(page_text) | set(tables_by_page)):
            pages.append(
                PageContent(
                    page_number=page_number,
                    text="\n\n".join(page_text.get(page_number, [])),
                    tables=tables_by_page.get(page_number, []),
                )
            )
        if not pages:
            msg = f"docling produced no content for {resolved.name}"
            raise ParseError(msg)

        full_text = "\n".join(page.text for page in pages)
        return ParsedDocument(
            doc_id=doc_id or derive_doc_id(resolved.name, full_text),
            source_file=resolved.name,
            source_path=str(resolved),
            parser=self.name,
            pages=pages,
            metadata={
                "n_tables": sum(len(page.tables) for page in pages),
                "empty_pages": [page.page_number for page in pages if page.is_empty],
                "ocr": self._settings.do_ocr,
            },
        )

    def _build_converter(self) -> Any:
        with self._lock:
            if self._converter is not None:
                return self._converter
            try:
                from docling.datamodel.base_models import InputFormat
                from docling.datamodel.pipeline_options import PdfPipelineOptions
                from docling.document_converter import DocumentConverter, PdfFormatOption
            except ImportError as exc:  # pragma: no cover - optional extra
                msg = "docling is not installed: pip install 'fin-doc-intel[docling]'"
                raise ParserUnavailableError(msg) from exc

            options = PdfPipelineOptions()
            options.do_ocr = self._settings.do_ocr
            options.do_table_structure = self._settings.do_table_structure
            self._converter = DocumentConverter(
                format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)}
            )
            return self._converter

    @staticmethod
    def _page_number(item: Any) -> int | None:
        prov = getattr(item, "prov", None)
        if not prov:
            return None
        try:
            page_no = int(prov[0].page_no)
        except (AttributeError, TypeError, ValueError):
            return None
        return page_no if page_no > 0 else None

    @staticmethod
    def _table_markdown(item: Any, document: Any) -> str:
        try:
            return str(item.export_to_markdown(doc=document))
        except TypeError:  # older docling requires no doc argument
            try:
                return str(item.export_to_markdown())
            except Exception:  # pragma: no cover - serializer failures
                return ""
        except Exception:  # pragma: no cover - serializer failures
            return ""

    @staticmethod
    def _caption(item: Any, document: Any) -> str | None:
        caption_fn = getattr(item, "caption_text", None)
        if not callable(caption_fn):
            return None
        try:
            caption = str(caption_fn(document) or "").strip()
        except TypeError:
            try:
                caption = str(caption_fn() or "").strip()
            except Exception:  # pragma: no cover - caption failures
                return None
        except Exception:  # pragma: no cover - caption failures
            return None
        return caption or None


def build_parser(settings: Settings) -> DocumentParser:
    """Instantiate the configured parser backend."""
    if settings.parsing.backend == "docling":
        return DoclingParser(settings.parsing)
    return PdfPlumberParser(settings.parsing)
