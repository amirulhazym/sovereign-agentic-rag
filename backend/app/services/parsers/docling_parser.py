"""IBM Docling + RapidOCR unified CPU DocumentParser with zero import-time side effects.

Supports `.pdf`, `.md`, `.txt`, `.docx`, `.xlsx`, `.csv`, `.png`, and `.jpg`:
- Uses IBM Docling + RapidOCR (`TableFormer` + ONNX OCR) lazily when `docling` is installed.
- Uses lightweight CPU fallbacks (`PyMuPDF4LLM`, `python-docx`, `openpyxl`, stdlib `csv`, and
  `rapidocr_onnxruntime`) when `docling` is absent (for fast CI runs and minimal footprints).
- Extracts BOTH searchable Markdown tables AND structured `ParsedTable` objects for `.xlsx`/`.csv`.
"""

import csv
import io
import logging
import re
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

from app.core.exceptions import UnsupportedDocumentTypeError
from app.services.parsers.base import (
    ExtractedPage,
    ParsedDocumentResult,
    ParsedTable,
    SupportedDocType,
)

logger = logging.getLogger(__name__)

_SUPPORTED_EXTENSIONS: dict[str, SupportedDocType] = {
    ".pdf": "pdf",
    ".md": "md",
    ".markdown": "md",
    ".txt": "txt",
    ".docx": "docx",
    ".xlsx": "xlsx",
    ".csv": "csv",
    ".png": "png",
    ".jpg": "jpg",
    ".jpeg": "jpg",
}

_GOOGLE_DOC_RE = re.compile(r"https?://docs\.google\.com/document/d/([A-Za-z0-9_-]+)")
_GOOGLE_SHEET_RE = re.compile(r"https?://docs\.google\.com/spreadsheets/d/([A-Za-z0-9_-]+)")


def detect_supported_doc_type(filename: str) -> SupportedDocType:
    """Validate and resolve canonical SupportedDocType from filename extension."""
    lowered = filename.lower().strip()
    for ext, doc_type in _SUPPORTED_EXTENSIONS.items():
        if lowered.endswith(ext):
            return doc_type
    raise UnsupportedDocumentTypeError(filename)


def normalize_google_export_url(url: str) -> tuple[str, SupportedDocType]:
    """Convert a public Google Docs or Google Sheets share URL into a direct export download URL."""
    cleaned = url.strip()
    doc_match = _GOOGLE_DOC_RE.search(cleaned)
    if doc_match:
        doc_id = doc_match.group(1)
        return f"https://docs.google.com/document/d/{doc_id}/export?format=docx", "docx"
    sheet_match = _GOOGLE_SHEET_RE.search(cleaned)
    if sheet_match:
        sheet_id = sheet_match.group(1)
        return f"https://docs.google.com/spreadsheets/d/{sheet_id}/export?format=xlsx", "xlsx"
    raise ValueError(
        "Unsupported Google export URL. Provide a docs.google.com/document or /spreadsheets link."
    )


def _rows_to_markdown_table(
    columns: list[str], rows: list[dict[str, Any]], max_rows: int = 80
) -> str:
    if not columns:
        return ""
    header = "| " + " | ".join(c.replace("|", "/") for c in columns) + " |"
    sep = "| " + " | ".join("---" for _ in columns) + " |"
    lines = [header, sep]
    for row in rows[:max_rows]:
        cells = [
            str(row.get(col, "")).replace("\n", " ").replace("|", "/").strip()
            for col in columns
        ]
        lines.append("| " + " | ".join(cells) + " |")
    if len(rows) > max_rows:
        lines.append(
            f"\n*(Showing first {max_rows} of {len(rows)} rows; "
            "full table stored for SQL queries.)*"
        )
    return "\n".join(lines)


def _extract_text_pages(file_bytes: bytes) -> list[ExtractedPage]:
    decoded = file_bytes.decode("utf-8", errors="replace").strip()
    if not decoded:
        return []
    marker_pattern = re.compile(r"<!--\s*page:\s*(\d+)\s*-->", flags=re.IGNORECASE)
    matches = list(marker_pattern.finditer(decoded))
    if matches:
        pages: list[ExtractedPage] = []
        first_chunk = decoded[: matches[0].start()].strip()
        if first_chunk:
            pages.append(ExtractedPage(page_number=1, markdown=first_chunk))
        for i, match in enumerate(matches):
            page_num = int(match.group(1))
            start = match.end()
            end = matches[i + 1].start() if i + 1 < len(matches) else len(decoded)
            body = decoded[start:end].strip()
            if body:
                pages.append(ExtractedPage(page_number=page_num, markdown=body))
        return pages
    if "\f" in decoded:
        return [
            ExtractedPage(page_number=idx, markdown=part.strip())
            for idx, part in enumerate(decoded.split("\f"), start=1)
            if part.strip()
        ]
    return [ExtractedPage(page_number=1, markdown=decoded)]


def _extract_csv(file_bytes: bytes, filename: str) -> tuple[list[ExtractedPage], list[ParsedTable]]:
    decoded = file_bytes.decode("utf-8-sig", errors="replace")
    reader = csv.reader(io.StringIO(decoded))
    raw_rows = [row for row in reader if any(cell.strip() for cell in row)]
    if not raw_rows:
        return [], []
    columns = [col.strip() or f"col_{idx}" for idx, col in enumerate(raw_rows[0], start=1)]
    data_rows: list[dict[str, Any]] = []
    for raw in raw_rows[1:]:
        row_dict: dict[str, Any] = {}
        for idx, col in enumerate(columns):
            row_dict[col] = raw[idx].strip() if idx < len(raw) else ""
        data_rows.append(row_dict)

    table_name = Path(filename).stem
    md_table = _rows_to_markdown_table(columns, data_rows)
    parsed_table = ParsedTable(
        table_name=table_name,
        columns=columns,
        rows=data_rows,
        row_count=len(data_rows),
        markdown_preview=md_table,
    )
    page_md = (
        f"# {table_name}\n\n"
        f"Columns: {', '.join(columns)} ({len(data_rows)} rows)\n\n"
        f"{md_table}"
    )
    return [ExtractedPage(page_number=1, markdown=page_md)], [parsed_table]


def _extract_xlsx(file_bytes: bytes) -> tuple[list[ExtractedPage], list[ParsedTable]]:
    from openpyxl import load_workbook

    wb = load_workbook(io.BytesIO(file_bytes), read_only=True, data_only=True)
    pages: list[ExtractedPage] = []
    tables: list[ParsedTable] = []
    try:
        for sheet_idx, sheet_name in enumerate(wb.sheetnames, start=1):
            ws = wb[sheet_name]
            raw_rows = [
                ["" if cell is None else cell for cell in row]
                for row in ws.iter_rows(values_only=True)
                if any(cell is not None and str(cell).strip() != "" for cell in row)
            ]
            if not raw_rows:
                continue
            columns = [
                str(col).strip() or f"col_{idx}" for idx, col in enumerate(raw_rows[0], start=1)
            ]
            data_rows: list[dict[str, Any]] = []
            for raw in raw_rows[1:]:
                row_dict: dict[str, Any] = {}
                for idx, col in enumerate(columns):
                    val = raw[idx] if idx < len(raw) else ""
                    row_dict[col] = val if isinstance(val, (int, float)) else str(val).strip()
                data_rows.append(row_dict)

            md_table = _rows_to_markdown_table(columns, data_rows)
            tables.append(
                ParsedTable(
                    table_name=sheet_name,
                    columns=columns,
                    rows=data_rows,
                    row_count=len(data_rows),
                    markdown_preview=md_table,
                )
            )
            page_md = (
                f"# Sheet: {sheet_name}\n\n"
                f"Columns: {', '.join(columns)} ({len(data_rows)} rows)\n\n"
                f"{md_table}"
            )
            pages.append(ExtractedPage(page_number=sheet_idx, markdown=page_md))
    finally:
        wb.close()
    return pages, tables


def _extract_docx(file_bytes: bytes) -> list[ExtractedPage]:
    from docx import Document as DocxDocument

    doc = DocxDocument(io.BytesIO(file_bytes))
    blocks: list[str] = []
    for para in doc.paragraphs:
        text = para.text.strip()
        if not text:
            continue
        style_name = (para.style.name or "").lower() if para.style else ""
        if "heading 1" in style_name:
            blocks.append(f"# {text}")
        elif "heading 2" in style_name:
            blocks.append(f"## {text}")
        elif "heading 3" in style_name:
            blocks.append(f"### {text}")
        else:
            blocks.append(text)

    for table in doc.tables:
        raw_rows = [
            [cell.text.strip().replace("\n", " ") for cell in row.cells] for row in table.rows
        ]
        if not raw_rows:
            continue
        cols = [c or f"col_{i}" for i, c in enumerate(raw_rows[0], start=1)]
        row_dicts = [
            {cols[i]: (r[i] if i < len(r) else "") for i in range(len(cols))}
            for r in raw_rows[1:]
        ]
        blocks.append(_rows_to_markdown_table(cols, row_dicts))

    merged = "\n\n".join(b for b in blocks if b.strip()).strip()
    return [ExtractedPage(page_number=1, markdown=merged)] if merged else []


def _default_rapidocr_runner(image_bytes: bytes) -> str:
    """Lazy-load RapidOCR ONNX on CPU to extract text from images without PyTorch GPU overhead."""
    from rapidocr_onnxruntime import RapidOCR

    engine = RapidOCR()
    result, _ = engine(image_bytes)
    if not result:
        return ""
    lines = [str(entry[1]).strip() for entry in result if len(entry) >= 2 and str(entry[1]).strip()]
    return "\n".join(lines)


class DoclingRapidOCRParser:
    """Default CPU DocumentParser combining IBM Docling (when installed) + RapidOCR ONNX."""

    engine_name: str = "docling_rapidocr"

    def __init__(
        self,
        *,
        prefer_docling: bool = True,
        ocr_runner: Callable[[bytes], str] | None = None,
    ) -> None:
        self._prefer_docling = prefer_docling
        self._ocr_runner = ocr_runner or _default_rapidocr_runner

    def _try_docling_convert(self, file_bytes: bytes, filename: str) -> list[ExtractedPage] | None:
        if not self._prefer_docling:
            return None
        try:
            from docling.datamodel.base_models import InputFormat
            from docling.datamodel.pipeline_options import PdfPipelineOptions, RapidOcrOptions
            from docling.document_converter import DocumentConverter, PdfFormatOption
        except ImportError:
            return None

        suffix = Path(filename).suffix or ".pdf"
        pipeline_opts = PdfPipelineOptions(
            do_ocr=True,
            do_table_structure=True,
            ocr_options=RapidOcrOptions(),
        )
        converter = DocumentConverter(
            format_options={
                InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_opts),
            }
        )
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=True) as tmp:
            tmp.write(file_bytes)
            tmp.flush()
            result = converter.convert(tmp.name)
            md = result.document.export_to_markdown().strip()
        return [ExtractedPage(page_number=1, markdown=md)] if md else []

    def _extract_pdf_with_ocr_fallback(self, file_bytes: bytes) -> tuple[list[ExtractedPage], bool]:
        import pymupdf
        import pymupdf4llm

        pages: list[ExtractedPage] = []
        ocr_applied = False
        with pymupdf.open(stream=file_bytes, filetype="pdf") as pdf_doc:
            page_chunks = pymupdf4llm.to_markdown(pdf_doc, page_chunks=True)
            for idx, chunk in enumerate(page_chunks, start=1):
                raw_text = str(chunk.get("text", "")).strip()
                meta = chunk.get("metadata") or {}
                page_num = int(meta.get("page", idx)) if isinstance(meta, dict) else idx
                if not raw_text and idx - 1 < len(pdf_doc):
                    # Scanned PDF page fallback: rasterize and run RapidOCR ONNX
                    pix = pdf_doc[idx - 1].get_pixmap(dpi=180)
                    ocr_text = self._ocr_runner(pix.tobytes("png")).strip()
                    if ocr_text:
                        raw_text = ocr_text
                        ocr_applied = True
                if raw_text:
                    pages.append(ExtractedPage(page_number=page_num, markdown=raw_text))
        return pages, ocr_applied

    def parse(self, file_bytes: bytes, filename: str) -> ParsedDocumentResult:
        """Parse any supported enterprise format into normalized Markdown pages + tabular rows."""
        doc_type = detect_supported_doc_type(filename)

        if doc_type in {"md", "txt"}:
            return ParsedDocumentResult(
                doc_type=doc_type,
                pages=_extract_text_pages(file_bytes),
                parser_engine=self.engine_name,
            )

        if doc_type == "csv":
            pages, tables = _extract_csv(file_bytes, filename)
            return ParsedDocumentResult(
                doc_type="csv",
                pages=pages,
                tables=tables,
                parser_engine=self.engine_name,
            )

        if doc_type == "xlsx":
            pages, tables = _extract_xlsx(file_bytes)
            return ParsedDocumentResult(
                doc_type="xlsx",
                pages=pages,
                tables=tables,
                parser_engine=self.engine_name,
            )

        if doc_type in {"png", "jpg"}:
            ocr_text = self._ocr_runner(file_bytes).strip()
            pages = (
                [
                    ExtractedPage(
                        page_number=1,
                        markdown=f"# OCR Extracted Document: {filename}\n\n{ocr_text}",
                    )
                ]
                if ocr_text
                else []
            )
            return ParsedDocumentResult(
                doc_type=doc_type,
                pages=pages,
                parser_engine=self.engine_name,
                ocr_applied=True,
            )

        if doc_type == "docx":
            docling_pages = self._try_docling_convert(file_bytes, filename)
            if docling_pages is not None:
                return ParsedDocumentResult(
                    doc_type="docx",
                    pages=docling_pages,
                    parser_engine=self.engine_name,
                )
            return ParsedDocumentResult(
                doc_type="docx",
                pages=_extract_docx(file_bytes),
                parser_engine=self.engine_name,
            )

        # PDF path: prefer Docling+RapidOCR when installed, else PyMuPDF4LLM + RapidOCR fallback
        docling_pages = self._try_docling_convert(file_bytes, filename)
        if docling_pages is not None:
            return ParsedDocumentResult(
                doc_type="pdf",
                pages=docling_pages,
                parser_engine=self.engine_name,
                ocr_applied=True,
            )
        pdf_pages, ocr_applied = self._extract_pdf_with_ocr_fallback(file_bytes)
        return ParsedDocumentResult(
            doc_type="pdf",
            pages=pdf_pages,
            parser_engine=self.engine_name,
            ocr_applied=ocr_applied,
        )
