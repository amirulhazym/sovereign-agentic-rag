"""Unified multi-format DocumentParser seam (Docling + RapidOCR + Tabular store)."""

from app.services.parsers.base import (
    DocumentParser,
    ParsedDocumentResult,
    ParsedTable,
    SupportedDocType,
)
from app.services.parsers.docling_parser import (
    DoclingRapidOCRParser,
    normalize_google_export_url,
)
from app.services.parsers.registry import DocumentParserRegistry
from app.services.parsers.tabular_query import (
    TabularQueryResult,
    TabularQuerySpec,
    execute_tabular_query,
)

__all__ = [
    "DoclingRapidOCRParser",
    "DocumentParser",
    "DocumentParserRegistry",
    "ParsedDocumentResult",
    "ParsedTable",
    "SupportedDocType",
    "TabularQueryResult",
    "TabularQuerySpec",
    "execute_tabular_query",
    "normalize_google_export_url",
]
