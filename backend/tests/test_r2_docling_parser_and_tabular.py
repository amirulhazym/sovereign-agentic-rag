"""Deterministic TDD tests for Workstream R2: DocumentParser seam, tabular SQLite store & KB."""

import io
import json
from pathlib import Path

import pytest
from docx import Document as DocxDocument
from openpyxl import Workbook
from PIL import Image

from app.core.exceptions import UnsupportedDocumentTypeError
from app.providers.embeddings import FakeEmbeddingProvider
from app.repositories.qdrant_repo import InMemoryVectorRepository
from app.repositories.sqlite_repo import SQLiteRepository
from app.schemas.workspace import CollectionCreate, DocumentStatus
from app.services.chunking import detect_doc_type
from app.services.ingestion import DocumentIngestionService
from app.services.parsers.docling_parser import (
    DoclingRapidOCRParser,
    normalize_google_export_url,
)
from app.services.parsers.registry import DocumentParserRegistry
from app.services.parsers.tabular_query import TabularQuerySpec, execute_tabular_query


def _make_docx_bytes() -> bytes:
    doc = DocxDocument()
    doc.add_heading("Employment Act Summary", level=1)
    doc.add_paragraph("Standard weekly hours are capped at 45 hours under the 2022 amendment.")
    table = doc.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "Leave Type"
    table.cell(0, 1).text = "Days"
    table.cell(1, 0).text = "Maternity"
    table.cell(1, 1).text = "98"
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def _make_xlsx_bytes() -> bytes:
    wb = Workbook()
    ws = wb.active
    ws.title = "Budget2026"
    ws.append(["Department", "Region", "Spend_MYR"])
    ws.append(["Engineering", "KL", 12500.50])
    ws.append(["Engineering", "Penang", 7499.50])
    ws.append(["Compliance", "KL", 5000.00])
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def _make_png_bytes() -> bytes:
    img = Image.new("RGB", (120, 40), color=(255, 255, 255))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_detect_doc_type_supports_all_v32_formats_and_rejects_unknown() -> None:
    """Verify pdf, md, txt, docx, xlsx, csv, png, jpg are accepted and unknown types fail."""
    assert detect_doc_type("act_265.pdf") == "pdf"
    assert detect_doc_type("spec.md") == "md"
    assert detect_doc_type("notes.markdown") == "md"
    assert detect_doc_type("readme.txt") == "txt"
    assert detect_doc_type("policy.docx") == "docx"
    assert detect_doc_type("metrics.xlsx") == "xlsx"
    assert detect_doc_type("data.csv") == "csv"
    assert detect_doc_type("diagram.png") == "png"
    assert detect_doc_type("scan.jpg") == "jpg"
    assert detect_doc_type("scan.jpeg") == "jpg"
    with pytest.raises(UnsupportedDocumentTypeError):
        detect_doc_type("malware.exe")


def test_parse_docx_extracts_headings_prose_and_markdown_tables() -> None:
    """Verify .docx parsing yields clean Markdown headings and reconstructed GFM tables."""
    parser = DoclingRapidOCRParser(prefer_docling=False)
    result = parser.parse(_make_docx_bytes(), "employment_summary.docx")
    assert len(result.pages) == 1
    md = result.pages[0].markdown
    assert "Employment Act Summary" in md
    assert "45 hours" in md
    assert "| Leave Type | Days |" in md
    assert "| Maternity | 98 |" in md


def test_parse_csv_and_xlsx_extract_markdown_and_structured_tables() -> None:
    """Verify .csv and .xlsx produce both searchable Markdown pages and structured table rows."""
    parser = DoclingRapidOCRParser(prefer_docling=False)

    csv_bytes = b"Category,Quarter,Revenue\nCloud,Q1,100\nCloud,Q2,250\nLocal,Q1,50\n"
    csv_res = parser.parse(csv_bytes, "revenue.csv")
    assert len(csv_res.pages) == 1
    assert "| Category | Quarter | Revenue |" in csv_res.pages[0].markdown
    assert len(csv_res.tables) == 1
    assert csv_res.tables[0].row_count == 3
    assert csv_res.tables[0].columns == ["Category", "Quarter", "Revenue"]

    xlsx_res = parser.parse(_make_xlsx_bytes(), "budget.xlsx")
    assert len(xlsx_res.pages) == 1
    assert "Budget2026" in xlsx_res.pages[0].markdown
    assert len(xlsx_res.tables) == 1
    assert xlsx_res.tables[0].table_name == "Budget2026"
    assert xlsx_res.tables[0].row_count == 3


def test_parse_image_invokes_ocr_seam_and_marks_ocr_applied() -> None:
    """Verify .png/.jpg runs through the pluggable OCR seam with zero import-time model load."""
    parser = DoclingRapidOCRParser(
        prefer_docling=False,
        ocr_runner=lambda _img_bytes: "Invoice Total: RM 1,450.00\nStatus: PAID",
    )
    res = parser.parse(_make_png_bytes(), "receipt.png")
    assert res.ocr_applied is True
    assert len(res.pages) == 1
    assert "RM 1,450.00" in res.pages[0].markdown


def test_normalize_google_export_urls_for_docs_and_sheets() -> None:
    """Verify Google Docs and Google Sheets URLs convert to direct .docx / .xlsx export links."""
    doc_url, doc_ext = normalize_google_export_url(
        "https://docs.google.com/document/d/1AbCdEfGhIjK/edit?usp=sharing"
    )
    assert doc_url == "https://docs.google.com/document/d/1AbCdEfGhIjK/export?format=docx"
    assert doc_ext == "docx"

    sheet_url, sheet_ext = normalize_google_export_url(
        "https://docs.google.com/spreadsheets/d/9XyZwVuTsRq/edit#gid=0"
    )
    assert sheet_url == "https://docs.google.com/spreadsheets/d/9XyZwVuTsRq/export?format=xlsx"
    assert sheet_ext == "xlsx"


async def test_ingestion_persists_tabular_dataset_and_executes_exact_aggregations(
    tmp_path: Path,
) -> None:
    """Ingesting .xlsx stores searchable ParentChunks + SQLite rows for exact deterministic math."""
    sqlite_repo = SQLiteRepository(f"sqlite+aiosqlite:///{(tmp_path / 'r2_tab.db').as_posix()}")
    await sqlite_repo.init_schema()
    vector_repo = InMemoryVectorRepository()
    embedder = FakeEmbeddingProvider(dense_dim=16)

    try:
        await sqlite_repo.create_collection(
            CollectionCreate(id="structured_data_visual_ocr", name="Structured Data & OCR")
        )
        ingestion = DocumentIngestionService(
            sqlite_repo=sqlite_repo,
            vector_repo=vector_repo,
            embedding_provider=embedder,
            parser=DoclingRapidOCRParser(prefer_docling=False),
        )
        dispatch = await ingestion.prepare_upload(
            collection_id="structured_data_visual_ocr",
            filename="budget.xlsx",
            file_bytes=_make_xlsx_bytes(),
        )
        final_doc = await ingestion.process_document(
            doc_id=dispatch.document.doc_id,
            collection_id="structured_data_visual_ocr",
            filename="budget.xlsx",
            file_bytes=_make_xlsx_bytes(),
        )
        assert final_doc.status == DocumentStatus.READY
        assert final_doc.doc_type == "xlsx"

        # Structured table persisted in SQLite
        tables = await sqlite_repo.list_document_tables(final_doc.doc_id)
        assert len(tables) == 1
        assert tables[0].table_name == "Budget2026"
        assert tables[0].row_count == 3

        # Exact deterministic sum by Department (Engineering = 12500.50 + 7499.50 = 20000.0)
        agg = execute_tabular_query(
            tables[0],
            TabularQuerySpec(
                group_by="Department",
                metric_column="Spend_MYR",
                aggregation="sum",
            ),
        )
        by_dept = {row["group"]: row["value"] for row in agg.rows}
        assert by_dept["Engineering"] == pytest.approx(20000.0)
        assert by_dept["Compliance"] == pytest.approx(5000.0)

        # Exact filtered average for Region == KL
        kl_avg = execute_tabular_query(
            tables[0],
            TabularQuerySpec(
                filters={"Region": "KL"},
                metric_column="Spend_MYR",
                aggregation="avg",
            ),
        )
        assert kl_avg.scalar_value == pytest.approx(8750.25)
    finally:
        await sqlite_repo.close()


def test_document_parser_registry_exposes_cpu_default_and_gpu_extension_seam() -> None:
    """Verify DocumentParserRegistry defaults to docling_rapidocr with documented seams."""
    registry = DocumentParserRegistry()
    default_parser = registry.get_parser()
    assert default_parser.engine_name == "docling_rapidocr"
    engines = {e["id"] for e in registry.list_engines()}
    assert "docling_rapidocr" in engines
    assert "paddleocr_vl" in engines


def test_real_kb_manifest_contains_curated_multi_format_public_sources() -> None:
    """Verify data/real_kb_manifest.json cites >=18 official public HTTPS multi-format docs."""
    repo_root = Path(__file__).resolve().parents[2]
    manifest_path = repo_root / "data" / "real_kb_manifest.json"
    assert manifest_path.is_file()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    collections = {c["id"] for c in manifest["collections"]}
    assert {
        "my_regulatory_employment",
        "ai_engineering_reference",
        "structured_data_visual_ocr",
    }.issubset(collections)

    docs = manifest["documents"]
    assert len(docs) >= 18
    formats = {d["format"] for d in docs}
    assert {"pdf", "md", "csv", "png"}.issubset(formats)
    for item in docs:
        assert item["source_url"].startswith("https://")
        assert item["license"]
        assert "example.com" not in item["source_url"]
