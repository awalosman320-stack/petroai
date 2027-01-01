"""Phase 11 tests: PDF reading, document Q&A, parameter verification, reports and exports."""

from __future__ import annotations

import io
import json
from pathlib import Path
from types import SimpleNamespace

import docx
import pandas as pd
import pymupdf
import pytest

from petroai.ai.client import ClaudeClient
from petroai.config.settings import Settings, get_settings
from petroai.documents.chunker import FULL_TEXT_LIMIT, chunk_document, document_context
from petroai.documents.pdf_reader import (
    DocumentError,
    page_tables,
    read_pdf,
    render_page_png,
    store_pdf,
)
from petroai.engineering.registry import BY_KEY
from petroai.reports.builder import (
    SAFETY_STATEMENT,
    CalculationSection,
    Report,
    TableSection,
    TextSection,
    to_docx,
    to_markdown,
    to_pdf,
)
from petroai.services.document_service import DocumentService, cited_pages, parse_parameters
from petroai.services.report_service import executive_summary, export
from tests.unit.test_assistant import FakeMessages


def make_pdf(extra_pages: int = 0) -> bytes:
    doc = pymupdf.open()
    p1 = doc.new_page()
    p1.insert_text((72, 72), "Well A-7 drilling summary", fontsize=16)
    p1.insert_text((72, 110), "The 8.5 in section was drilled with 10.5 ppg mud to 9,800 ft TVD.")
    p1.insert_text((72, 130), "Formation pressure at TD was estimated at 5,150 psi.")
    # simple ruled table
    y0 = 170
    rows = [("Depth (ft)", "Mud weight (ppg)"), ("8,000", "10.2"), ("9,800", "10.5")]
    for r, (a, b) in enumerate(rows):
        y = y0 + r * 20
        p1.insert_text((80, y + 14), a)
        p1.insert_text((230, y + 14), b)
    for r in range(len(rows) + 1):
        p1.draw_line((72, y0 + r * 20), (372, y0 + r * 20))
    for x in (72, 222, 372):
        p1.draw_line((x, y0), (x, y0 + 20 * len(rows)))
    p2 = doc.new_page()  # image-only page, like a scan
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 60, 60), 1)
    pix.clear_with(200)
    p2.insert_image(pymupdf.Rect(72, 72, 272, 272), pixmap=pix)
    p3 = doc.new_page()
    p3.insert_text(
        (72, 72), "Conclusion: permeability of 45 md and porosity of 0.18 were measured."
    )
    for i in range(extra_pages):
        pg = doc.new_page()
        for line in range(40):
            pg.insert_text((50, 40 + line * 18), f"Filler page {i} line {line} routine text " * 2)
    doc.set_metadata({"title": "Well A-7 end of well report"})
    return doc.tobytes()


@pytest.fixture
def stored(tmp_path: Path) -> Path:
    return store_pdf(make_pdf(), "A-7 EOWR.pdf", tmp_path / "docs")


# --- Reading ---------------------------------------------------------------------------------


def test_read_pdf_pages_tables_and_scans(stored: Path) -> None:
    doc = read_pdf(stored)
    assert doc.page_count == 3 and doc.title == "Well A-7 end of well report"
    assert "10.5 ppg" in doc.page(1).text
    assert doc.scanned_pages == [2]
    assert not doc.page(1).tables  # tables are found on demand, not on upload
    assert page_tables(stored, 1), "ruled table not detected"
    assert read_pdf(stored, extract_tables=True).page(1).tables
    assert render_page_png(stored, 1).startswith(b"\x89PNG")


def test_store_pdf_validates_and_keeps_bytes(tmp_path: Path) -> None:
    data = make_pdf()
    path = store_pdf(data, "x.pdf", tmp_path)
    assert path.read_bytes() == data
    with pytest.raises(DocumentError):
        store_pdf(b"not a pdf", "x.pdf", tmp_path)


def test_chunks_keep_page_numbers(stored: Path) -> None:
    doc = read_pdf(stored)
    chunks = chunk_document(doc)
    assert {c.page for c in chunks} >= {1, 3}
    text, pages = document_context(doc, "What mud weight?")
    assert "[Page 1]" in text and pages == [1, 3]  # small doc: everything is sent


def test_long_document_retrieves_relevant_page(tmp_path: Path) -> None:
    path = store_pdf(make_pdf(extra_pages=60), "long.pdf", tmp_path)
    doc = read_pdf(path)
    assert doc.char_count > FULL_TEXT_LIMIT
    text, pages = document_context(doc, "What was the permeability and porosity measured?")
    assert 3 in pages and "45 md" in text and len(pages) < doc.page_count


# --- Citations and parameter verification -------------------------------------------------------


def test_cited_pages() -> None:
    assert cited_pages("Mud was 10.5 ppg (p. 1); see also (pp. 3-5) and (p.12).") == [
        1,
        3,
        4,
        5,
        12,
    ]


def test_parameters_verified_against_page_text(stored: Path) -> None:
    doc = read_pdf(stored)
    raw = "Here you go:\n" + json.dumps(
        [
            {"parameter": "Mud weight", "value": 10.5, "unit": "ppg", "page": 1, "context": "x"},
            {"parameter": "TVD", "value": 9800, "unit": "ft", "page": 1, "context": "x"},
            {"parameter": "Mud weight", "value": 11.0, "unit": "ppg", "page": 1, "context": "x"},
            {"parameter": "Permeability", "value": 45, "unit": "md", "page": 1, "context": "x"},
            {"parameter": "Porosity", "value": 0.18, "unit": "fraction", "page": 3, "context": "x"},
        ]
    )
    verified = {(p.parameter, p.value): p.verified for p in parse_parameters(raw, doc)}
    assert verified[("Mud weight", 10.5)] and verified[("TVD", 9800.0)]
    assert not verified[("Mud weight", 11.0)]  # invented value
    assert not verified[("Permeability", 45.0)]  # real value, wrong page
    assert verified[("Porosity", 0.18)]
    assert parse_parameters("no json here", doc) == []


# --- Document service with a fake Claude --------------------------------------------------------


def fake_client(fake: FakeMessages) -> ClaudeClient:
    return ClaudeClient(
        Settings(_env_file=None, ANTHROPIC_API_KEY="sk-ant-x"), SimpleNamespace(messages=fake)
    )


def test_document_service_ask_and_explain() -> None:
    svc = DocumentService(get_settings())
    doc = svc.add(make_pdf(), "A-7.pdf")
    assert svc.stored() and svc.stored()[0] == doc.path
    fake = FakeMessages(chunks=["10.5 ppg (p. 1)"])
    stream, pages = svc.ask(fake_client(fake), doc, "What mud weight?")
    assert "".join(stream) == "10.5 ppg (p. 1)" and pages == [1, 3]
    sent = fake.calls[0]
    assert "[Page 1]" in sent["messages"][0]["content"] and "(p. N)" in sent["system"]
    text = svc.explain_page(fake_client(fake), doc, 2, "Explain the figure")
    assert text == "10.5 ppg (p. 1)"
    content = fake.calls[-1]["messages"][0]["content"]
    assert content[0]["type"] == "image" and content[0]["source"]["media_type"] == "image/png"


# --- Reports -----------------------------------------------------------------------------------


def sample_report() -> Report:
    calc = BY_KEY["hydrostatic_pressure"]
    return Report(
        "Well A-7 report",
        "Engineer",
        "Field X",
        sections=[
            TextSection("Summary", "Intro.\n\n- point one\n- point two"),
            CalculationSection(calc.run(**calc.defaults())),
            TableSection(
                "Data", pd.DataFrame({"Depth (ft)": [8000, 9800], "MW (ppg)": [10.2, 10.5]})
            ),
        ],
    )


def test_markdown_export() -> None:
    md = to_markdown(sample_report())
    assert md.startswith("# Well A-7 report") and SAFETY_STATEMENT in md
    assert "Result: 5,200.0 psi" in md and "## References" in md and "Bourgoyne" in md


def test_docx_export() -> None:
    document = docx.Document(io.BytesIO(to_docx(sample_report())))
    text = "\n".join(p.text for p in document.paragraphs)
    assert "Well A-7 report" in text and SAFETY_STATEMENT in text
    assert "Result: 5,200.0 psi" in text and "References" in text
    assert len(document.tables) == 2 and len(document.inline_shapes) == 1  # equation image


def test_pdf_export() -> None:
    pdf = pymupdf.open(stream=to_pdf(sample_report()), filetype="pdf")
    text = "".join(page.get_text() for page in pdf)
    assert "Well A-7 report" in text and "5,200.0 psi" in text and "References" in text
    assert "advisory and educational tool" in text
    assert any(page.get_images() for page in pdf)  # rendered equation


def test_export_dispatch() -> None:
    for fmt in ("Word (.docx)", "PDF", "Markdown"):
        assert export(sample_report(), fmt)


def test_executive_summary_flags_numbers_not_in_report() -> None:
    fake = FakeMessages(
        chunks=["Hydrostatic pressure is 5,200 psi at 10,000 ft; frac gradient 0.83 psi/ft."]
    )
    text, unverified = executive_summary(fake_client(fake), sample_report())
    assert "5,200 psi" in text and unverified == [0.83]


def test_adding_a_long_pdf_is_fast(tmp_path: Path) -> None:
    import time

    path = store_pdf(make_pdf(extra_pages=60), "long.pdf", tmp_path)
    start = time.perf_counter()
    read_pdf(path)
    assert time.perf_counter() - start < 3.0  # text only; tables are detected per page


def test_service_caches_page_tables() -> None:
    svc = DocumentService(get_settings())
    doc = svc.add(make_pdf(), "A-7.pdf")
    first = svc.tables(doc, 1)
    assert first and svc.tables(doc, 1) is first
