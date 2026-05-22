from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import fitz  # PyMuPDF
import pdfplumber
from loguru import logger


@dataclass
class PDFPage:
    page_number: int
    text: str
    tables: list[list[list[str]]] = field(default_factory=list)
    images: int = 0

@dataclass
class PDFDocument:
    source: str
    pages: list[PDFPage] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)

    @property
    def full_text(self) -> str:
        return "\n\n".join(p.text for p in self.pages)

    @property
    def page_count(self) -> int:
        return len(self.pages)


class PDFParser:
    """Extract text and tables from PDF files.

    Uses PyMuPDF (fitz) for fast text extraction and pdfplumber
    for accurate table detection.
    """

    def __init__(self, extract_tables: bool = True, extract_images_info: bool = False):
        self.extract_tables = extract_tables
        self.extract_images_info = extract_images_info

    def parse(self, source: str | Path | bytes) -> PDFDocument:
        path = Path(source) if isinstance(source, (str, Path)) else None
        doc = PDFDocument(source=str(path) if path else "<bytes>")

        try:
            if path and path.suffix.lower() != ".pdf":
                raise ValueError(f"Not a PDF file: {path}")

            doc.metadata = self._extract_meta(source)
            doc.pages = self._extract_pages(source)
            logger.info(f"Parsed {doc.page_count} pages from {doc.source}")
        except Exception:
            logger.exception(f"Failed to parse PDF: {doc.source}")
            raise

        return doc

    # ── metadata ──────────────────────────────────────────────

    def _extract_meta(self, source: str | Path | bytes) -> dict:
        with self._open_fitz(source) as fdoc:
            meta = fdoc.metadata or {}
            return {
                "title": meta.get("title", ""),
                "author": meta.get("author", ""),
                "subject": meta.get("subject", ""),
                "creator": meta.get("creator", ""),
                "producer": meta.get("producer", ""),
                "format": meta.get("format", ""),
                "page_count": fdoc.page_count,
            }

    # ── page extraction ───────────────────────────────────────

    def _extract_pages(self, source: str | Path | bytes) -> list[PDFPage]:
        pages: list[PDFPage] = []

        with self._open_fitz(source) as fdoc:
            for i in range(fdoc.page_count):
                page = fdoc[i]
                text = page.get_text("text").strip()
                pages.append(PDFPage(
                    page_number=i + 1,
                    text=self._clean_text(text),
                    images=self._count_images(page),
                ))

        if self.extract_tables:
            self._attach_tables(source, pages)

        return pages

    def _attach_tables(self, source: str | Path | bytes, pages: list[PDFPage]) -> None:
        try:
            with pdfplumber.open(source if isinstance(source, (str, Path)) else pdfplumber.open(source)) as pdf:
                for i, page in enumerate(pdf.pages):
                    if i < len(pages):
                        tables = page.extract_tables()
                        pages[i].tables = tables or []
        except Exception:
            logger.warning("Table extraction failed, skipping tables")

    # ── helpers ───────────────────────────────────────────────

    def _open_fitz(self, source: str | Path | bytes):
        if isinstance(source, bytes):
            return fitz.open(stream=source, filetype="pdf")
        return fitz.open(str(source))

    def _count_images(self, page: fitz.Page) -> int:
        if not self.extract_images_info:
            return 0
        return len(page.get_images(full=True))

    @staticmethod
    def _clean_text(text: str) -> str:
        text = re.sub(r"([a-z])\n([a-z])", r"\1 \2", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        text = re.sub(r"[ \t]{3,}", "  ", text)
        return text.strip()
