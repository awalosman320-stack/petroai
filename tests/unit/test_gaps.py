"""Tests for error paths found by the coverage report (Phase 12)."""

from __future__ import annotations

import io
from pathlib import Path
from types import SimpleNamespace

import anthropic
import httpx2
import pandas as pd
import pytest

from petroai.ai.client import ChatMessage, ClaudeClient
from petroai.ai.errors import ClaudeBillingError, ClaudeRateLimitError
from petroai.config.settings import Settings, get_settings
from petroai.data import loaders
from petroai.data.loaders import DataLoadError, load_table
from petroai.storage.db import Database, dispose_all, get_engine
from petroai.storage.models import Dataset

REQUEST = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")


def test_loader_rejects_oversized_file(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(loaders, "MAX_BYTES", 10)
    with pytest.raises(DataLoadError, match="larger"):
        load_table(b"a,b\n1,2\n3,4\n", "x.csv")


def test_loader_reads_latin1_and_tab_separated() -> None:
    data = "Tiefe\tDruck (psi)\n1000\t500\n1100\t560\n".encode("latin-1")
    df = load_table("Température\tX\n1\t2\n3\t4\n".encode("latin-1"), "x.txt")
    assert list(df.columns) == ["Température", "X"]
    assert load_table(data, "x.csv").shape == (2, 2)


def test_loader_wraps_corrupt_excel() -> None:
    with pytest.raises(DataLoadError, match="Could not read"):
        load_table(b"PK\x03\x04 not really a workbook", "broken.xlsx")


def test_loader_rejects_header_only_file() -> None:
    with pytest.raises(DataLoadError):
        load_table(b"a,b\n", "x.csv")


def test_excel_sheet_listing() -> None:
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer) as writer:
        pd.DataFrame({"a": [1]}).to_excel(writer, sheet_name="Drilling", index=False)
        pd.DataFrame({"b": [2]}).to_excel(writer, sheet_name="Production", index=False)
    assert loaders.excel_sheets(buffer.getvalue()) == ["Drilling", "Production"]


class ErrorMessages:
    def __init__(self, exc: Exception) -> None:
        self.exc = exc

    def create(self, **kwargs: object) -> None:
        raise self.exc


def _client(exc: Exception) -> ClaudeClient:
    return ClaudeClient(
        Settings(_env_file=None, ANTHROPIC_API_KEY="sk-ant-x"),
        SimpleNamespace(messages=ErrorMessages(exc)),
    )


def test_complete_and_create_translate_errors() -> None:
    rate = anthropic.RateLimitError(
        "slow", response=httpx2.Response(429, request=REQUEST), body=None
    )
    with pytest.raises(ClaudeRateLimitError):
        _client(rate).complete([ChatMessage("user", "q")], "s")
    credit = anthropic.BadRequestError(
        "Your credit balance is too low", response=httpx2.Response(400, request=REQUEST), body=None
    )
    with pytest.raises(ClaudeBillingError):
        _client(credit).create([{"role": "user", "content": "q"}], "s")


def test_database_rolls_back_on_error_and_shares_engine() -> None:
    url = get_settings().database_url
    assert get_engine(url) is get_engine(url)
    db = Database(url)
    with pytest.raises(RuntimeError), db.session() as s:
        s.add(
            Dataset(
                name="x",
                original_filename="x.csv",
                file_format="csv",
                sha256="0" * 64,
                raw_path="x",
                size_bytes=1,
            )
        )
        raise RuntimeError("boom")
    with db.session() as s:
        assert s.query(Dataset).count() == 0  # rolled back
    dispose_all()


def test_document_summary_notes_partial_pages(tmp_path: Path) -> None:
    from petroai.services.document_service import DocumentService
    from tests.unit.test_assistant import FakeMessages
    from tests.unit.test_documents_reports import make_pdf

    svc = DocumentService(get_settings())
    doc = svc.add(make_pdf(extra_pages=60), "long.pdf")
    fake = FakeMessages(chunks=["summary"])
    client = ClaudeClient(
        Settings(_env_file=None, ANTHROPIC_API_KEY="sk-ant-x"), SimpleNamespace(messages=fake)
    )
    assert "".join(svc.summarise(client, doc)) == "summary"
    assert "Only pages 1-15" in fake.calls[0]["messages"][0]["content"]
