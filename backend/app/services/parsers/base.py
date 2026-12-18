"""Protocol and immutable data contracts for pluggable multi-format DocumentParser engines."""

from typing import Any, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field

SupportedDocType = Literal["pdf", "md", "txt", "docx", "xlsx", "csv", "png", "jpg"]


class ExtractedPage(BaseModel):
    """Single document page or sheet normalized to Markdown text."""

    model_config = ConfigDict(frozen=True)

    page_number: int
    markdown: str


class ParsedTable(BaseModel):
    """Structured table extracted from .xlsx / .csv for deterministic SQL/numeric aggregation."""

    model_config = ConfigDict(frozen=True)

    table_name: str
    columns: list[str]
    rows: list[dict[str, Any]] = Field(default_factory=list)
    row_count: int = 0
    markdown_preview: str = ""


class ParsedDocumentResult(BaseModel):
    """Unified output emitted by every DocumentParser adapter."""

    model_config = ConfigDict(frozen=True)

    doc_type: SupportedDocType
    pages: list[ExtractedPage]
    tables: list[ParsedTable] = Field(default_factory=list)
    parser_engine: str = "docling_rapidocr"
    ocr_applied: bool = False


class DocumentParser(Protocol):
    """Seam swapping CPU Docling+RapidOCR with GPU PaddleOCR-VL or Cloud Vision OCR."""

    engine_name: str

    def parse(self, file_bytes: bytes, filename: str) -> ParsedDocumentResult: ...
