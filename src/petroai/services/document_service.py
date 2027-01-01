"""Document service: store PDFs, answer questions with page citations, extract and verify
parameters, and explain figures on a page."""

from __future__ import annotations

import base64
import json
import re
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from petroai.ai.client import ChatMessage, ClaudeClient
from petroai.ai.guardrails import extract_numbers
from petroai.ai.prompts_loader import load_prompt
from petroai.config.settings import Settings
from petroai.documents.chunker import document_context
from petroai.documents.pdf_reader import (
    Document,
    list_stored,
    page_tables,
    read_pdf,
    render_page_png,
    store_pdf,
)

_CITATION = re.compile(r"\(p{1,2}\.\s*(\d+)(?:\s*[-–]\s*(\d+))?\)")


@dataclass(frozen=True)
class ExtractedParameter:
    parameter: str
    value: float
    unit: str
    page: int
    context: str
    verified: bool  # the value is actually written on the cited page


def cited_pages(answer: str) -> list[int]:
    pages: set[int] = set()
    for start, end in _CITATION.findall(answer):
        a = int(start)
        pages.update(range(a, int(end) + 1) if end else [a])
    return sorted(pages)


def parse_parameters(raw: str, doc: Document) -> list[ExtractedParameter]:
    """Parse Claude's JSON and check each value against the text of the cited page."""
    start, end = raw.find("["), raw.rfind("]")
    if start < 0 or end <= start:
        return []
    try:
        items = json.loads(raw[start : end + 1])
    except json.JSONDecodeError:
        return []
    out = []
    for item in items if isinstance(items, list) else []:
        try:
            value = float(item["value"])
            page = int(item["page"])
        except (KeyError, TypeError, ValueError):
            continue
        on_page = (
            set(extract_numbers(doc.page(page).text)) if 1 <= page <= doc.page_count else set()
        )
        verified = any(abs(value - v) <= 1e-9 * max(1.0, abs(v)) for v in on_page)
        out.append(
            ExtractedParameter(
                str(item.get("parameter", "")),
                value,
                str(item.get("unit", "")),
                page,
                str(item.get("context", "")),
                verified,
            )
        )
    return out


class DocumentService:
    def __init__(self, settings: Settings) -> None:
        self.folder = settings.data_dir / "documents"
        self._cache: dict[Path, Document] = {}
        self._tables: dict[tuple[Path, int], list[pd.DataFrame]] = {}

    def add(self, data: bytes, filename: str) -> Document:
        return self.open(store_pdf(data, filename, self.folder))

    def stored(self) -> list[Path]:
        return list_stored(self.folder) if self.folder.exists() else []

    def open(self, path: Path) -> Document:
        if path not in self._cache:
            self._cache[path] = read_pdf(path)
        return self._cache[path]

    def tables(self, doc: Document, number: int) -> list[pd.DataFrame]:
        key = (doc.path, number)
        if key not in self._tables:
            self._tables[key] = page_tables(doc.path, number)
        return self._tables[key]

    @staticmethod
    def page_image(doc: Document, number: int) -> bytes:
        return render_page_png(doc.path, number)

    @staticmethod
    def _system(task: str) -> str:
        return load_prompt() + "\n\n" + load_prompt(task)

    def summarise(self, client: ClaudeClient, doc: Document) -> Iterator[str]:
        context, pages = document_context(doc)
        note = (
            ""
            if len(pages) == doc.page_count
            else f"(Only pages {pages[0]}-{pages[-1]} of {doc.page_count} were provided.)\n"
        )
        prompt = (
            f"Summarise this engineering document for a petroleum engineer: purpose, "
            f"main data and results, conclusions, and limitations. {note}\n\n"
            f"Document: {doc.title}\n\n{context}"
        )
        return client.stream([ChatMessage("user", prompt)], self._system("document_qa_v1"))

    def ask(
        self, client: ClaudeClient, doc: Document, question: str
    ) -> tuple[Iterator[str], list[int]]:
        context, pages = document_context(doc, question)
        prompt = (
            f"Document: {doc.title} ({doc.page_count} pages; passages provided from "
            f"pages {', '.join(map(str, pages))})\n\n{context}\n\nQuestion: {question}"
        )
        return client.stream([ChatMessage("user", prompt)], self._system("document_qa_v1")), pages

    def extract_parameters(self, client: ClaudeClient, doc: Document) -> list[ExtractedParameter]:
        context, _ = document_context(doc)
        result = client.complete(
            [ChatMessage("user", context)], self._system("document_extraction_v1")
        )
        return parse_parameters(result.text, doc)

    def explain_page(self, client: ClaudeClient, doc: Document, number: int, question: str) -> str:
        image = base64.b64encode(self.page_image(doc, number)).decode()
        content = [
            {
                "type": "image",
                "source": {"type": "base64", "media_type": "image/png", "data": image},
            },
            {
                "type": "text",
                "text": f"This is page {number} of '{doc.title}'. Extracted text "
                f"of the page for reference:\n{doc.page(number).text[:6000]}"
                f"\n\nTask: {question}\nDescribe only what is visible; "
                "say when values cannot be read precisely from a figure.",
            },
        ]
        response = client.create(
            [{"role": "user", "content": content}], self._system("document_qa_v1")
        )
        return "".join(b.text for b in response.content if getattr(b, "type", "") == "text")
