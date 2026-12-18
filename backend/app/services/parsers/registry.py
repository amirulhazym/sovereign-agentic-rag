"""Pluggable DocumentParserRegistry (CPU Docling+RapidOCR default + GPU/Cloud seams)."""

from typing import Any

from app.services.parsers.base import DocumentParser
from app.services.parsers.docling_parser import DoclingRapidOCRParser


class DocumentParserRegistry:
    """Selects active DocumentParser engine while keeping GPU/Cloud OCR seams pluggable."""

    def __init__(self, *, default_engine: str = "docling_rapidocr") -> None:
        self._default_engine = default_engine
        self._engines: dict[str, DocumentParser] = {
            "docling_rapidocr": DoclingRapidOCRParser(),
        }

    def register(self, engine_id: str, parser: DocumentParser) -> None:
        self._engines[engine_id] = parser

    def get_parser(self, engine_id: str | None = None) -> DocumentParser:
        key = engine_id or self._default_engine
        if key not in self._engines:
            raise KeyError(
                f"DocumentParser engine '{key}' is not registered. "
                f"Available: {list(self._engines.keys())}"
            )
        return self._engines[key]

    def list_engines(self) -> list[dict[str, Any]]:
        """Describe active and documented extension OCR engines for /studio diagnostics."""
        return [
            {
                "id": "docling_rapidocr",
                "status": "active",
                "hardware_tier": "16GB CPU / $0 Cloud",
                "description": (
                    "IBM Docling + RapidOCR ONNX default (~1.5-3 GB RAM, 1-2s/page on CPU, "
                    "unified PDF/DOCX/XLSX/CSV/MD/TXT/PNG/JPG ingestion)."
                ),
            },
            {
                "id": "paddleocr_vl",
                "status": "optional_gpu_seam",
                "hardware_tier": "GPU / >=16GB VRAM",
                "description": (
                    "PaddleOCR-VL-1.6 (0.9B VLM) seam for dense charts, math formulas, and "
                    "handwritten scans; deferred from CPU default to avoid 8-10GB RAM OOM."
                ),
            },
            {
                "id": "cloud_vision",
                "status": "optional_cloud_seam",
                "hardware_tier": "External Vision API (BYOK)",
                "description": (
                    "Optional cloud multimodal OCR fallback for complex scanned layouts."
                ),
            },
        ]
