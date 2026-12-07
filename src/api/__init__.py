"""HTTP API for the document intelligence agent."""

from __future__ import annotations

from api.main import app, create_app
from api.service import IngestionError, IngestResult, QueryService, RagService

__all__ = [
    "IngestResult",
    "IngestionError",
    "QueryService",
    "RagService",
    "app",
    "create_app",
]
