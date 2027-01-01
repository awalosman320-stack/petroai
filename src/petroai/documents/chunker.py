"""Split documents into page-referenced chunks and pick the ones relevant to a question."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from petroai.documents.pdf_reader import Document

CHUNK_CHARS = 1800
FULL_TEXT_LIMIT = 120_000  # send the whole document when it is this small


@dataclass(frozen=True)
class Chunk:
    page: int
    text: str


def chunk_document(doc: Document, size: int = CHUNK_CHARS) -> list[Chunk]:
    chunks: list[Chunk] = []
    for page in doc.pages:
        paragraphs = [p.strip() for p in page.text.split("\n\n") if p.strip()] or [page.text]
        buffer = ""
        for para in paragraphs:
            if buffer and len(buffer) + len(para) > size:
                chunks.append(Chunk(page.number, buffer))
                buffer = ""
            buffer = f"{buffer}\n\n{para}" if buffer else para
        if buffer.strip():
            chunks.append(Chunk(page.number, buffer))
        for i, table in enumerate(page.tables, start=1):
            chunks.append(Chunk(page.number, f"[Table {i}]\n" + table.to_csv(index=False)))
    return chunks


def relevant_chunks(chunks: list[Chunk], question: str, k: int = 12) -> list[Chunk]:
    """TF-IDF ranking; returned in page order so context reads naturally."""
    if len(chunks) <= k:
        return chunks
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    matrix = vectorizer.fit_transform([c.text for c in chunks] + [question])
    scores = (matrix[:-1] @ matrix[-1].T).toarray().ravel()
    top = sorted(np.argsort(scores)[::-1][:k])
    return [chunks[i] for i in top]


def document_context(doc: Document, question: str | None = None) -> tuple[str, list[int]]:
    """Text to send to Claude with [Page N] markers, and the pages included."""
    if doc.char_count <= FULL_TEXT_LIMIT or question is None:
        selected = chunk_document(doc)
        if doc.char_count > FULL_TEXT_LIMIT:  # summary of a long doc: first part only
            selected = [c for c in selected if c.page <= 15]
    else:
        selected = relevant_chunks(chunk_document(doc), question)
    pages = sorted({c.page for c in selected})
    text = "\n\n".join(f"[Page {c.page}]\n{c.text}" for c in selected)
    return text, pages
