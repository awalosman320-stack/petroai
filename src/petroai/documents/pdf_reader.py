"""Read engineering PDFs with PyMuPDF: text per page, tables, page images.

Nothing is modified; uploaded PDFs are stored as received (by SHA-256) and read on demand.
"""

from __future__ import annotations

import io
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
import pymupdf

from petroai.data.lineage import safe_filename, sha256_bytes

MAX_PDF_BYTES = 100 * 1024 * 1024
MAX_PAGES = 500
SCANNED_CHARS = 40  # pages with fewer extractable characters probably contain only images


class DocumentError(ValueError):
    pass


@dataclass
class PageContent:
    number: int  # 1-based, as printed in viewers
    text: str
    tables: list[pd.DataFrame] = field(default_factory=list)
    image_count: int = 0

    @property
    def likely_scanned(self) -> bool:
        return len(self.text.strip()) < SCANNED_CHARS and self.image_count > 0


@dataclass
class Document:
    name: str
    sha256: str
    path: Path
    title: str
    page_count: int
    pages: list[PageContent]

    @property
    def scanned_pages(self) -> list[int]:
        return [p.number for p in self.pages if p.likely_scanned]

    @property
    def char_count(self) -> int:
        return sum(len(p.text) for p in self.pages)

    def page(self, number: int) -> PageContent:
        return self.pages[number - 1]


def store_pdf(data: bytes, filename: str, folder: Path) -> Path:
    """Save the upload unchanged under its fingerprint; return the path."""
    if not data.startswith(b"%PDF"):
        raise DocumentError("This file is not a PDF.")
    if len(data) > MAX_PDF_BYTES:
        raise DocumentError("PDF is larger than 100 MB.")
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{sha256_bytes(data)[:12]}_{safe_filename(filename)}"
    if not path.exists():
        path.write_bytes(data)
    return path


def read_pdf(path: Path, extract_tables: bool = False) -> Document:
    """Read text from every page (fast). Tables are slow to detect, so by default they are
    found per page on demand with page_tables()."""
    data = path.read_bytes()
    try:
        doc = pymupdf.open(stream=data, filetype="pdf")
    except Exception as exc:  # malformed or encrypted PDFs raise various errors
        raise DocumentError(f"Could not open PDF: {exc}") from exc
    if doc.needs_pass:
        raise DocumentError("The PDF is password-protected.")
    if doc.page_count > MAX_PAGES:
        raise DocumentError(f"PDF has {doc.page_count} pages; the limit is {MAX_PAGES}.")
    pages = []
    page_iter: Any = doc  # PyMuPDF is untyped
    for i, page in enumerate(page_iter, start=1):
        tables = _tables_of(page) if extract_tables else []
        pages.append(PageContent(i, page.get_text("text"), tables, len(page.get_images())))
    title = (doc.metadata or {}).get("title") or path.stem.split("_", 1)[-1]
    name = path.name.split("_", 1)[-1]
    result = Document(name, sha256_bytes(data), path, title, doc.page_count, pages)
    doc.close()
    return result


def _tables_of(page: Any) -> list[pd.DataFrame]:
    tables: list[pd.DataFrame] = []
    try:
        for table in page.find_tables().tables:
            frame = table.to_pandas()
            if frame.shape[0] >= 1 and frame.shape[1] >= 2:
                tables.append(frame)
    except Exception:  # table detection is best-effort
        return []
    return tables


def page_tables(path: Path, number: int) -> list[pd.DataFrame]:
    """Detect tables on one page (about 0.2 s per page)."""
    with pymupdf.open(path) as doc:
        if not 1 <= number <= doc.page_count:
            raise DocumentError(f"Page {number} does not exist.")
        return _tables_of(doc[number - 1])


def render_page_png(path: Path, number: int, dpi: int = 130) -> bytes:
    """PNG image of one page (for viewing and for Claude's vision)."""
    with pymupdf.open(path) as doc:
        if not 1 <= number <= doc.page_count:
            raise DocumentError(f"Page {number} does not exist.")
        pixmap = doc[number - 1].get_pixmap(dpi=dpi)
        buffer = io.BytesIO(pixmap.tobytes("png"))
    return buffer.getvalue()


def list_stored(folder: Path) -> list[Path]:
    return sorted(folder.glob("*.pdf"), key=lambda p: p.stat().st_mtime, reverse=True)
