"""Report service: AI executive summary (number-checked) and exports."""

from __future__ import annotations

from petroai.ai.client import ChatMessage, ClaudeClient
from petroai.ai.guardrails import extract_numbers, unverified_numbers
from petroai.ai.prompts_loader import load_prompt
from petroai.reports.builder import Report, to_docx, to_markdown, to_pdf

FORMATS = {
    "Word (.docx)": (
        "docx",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ),
    "PDF": ("pdf", "application/pdf"),
    "Markdown": ("md", "text/markdown"),
}


def executive_summary(client: ClaudeClient, report: Report) -> tuple[str, list[float]]:
    """Return the summary and any numbers in it that are not found in the report."""
    content = to_markdown(report)
    system = load_prompt() + "\n\n" + load_prompt("report_summary_v1")
    text = client.complete([ChatMessage("user", content)], system).text.strip()
    return text, unverified_numbers(text, set(extract_numbers(content)))


def export(report: Report, fmt: str) -> bytes:
    kind = FORMATS[fmt][0]
    if kind == "docx":
        return to_docx(report)
    if kind == "pdf":
        return to_pdf(report)
    return to_markdown(report).encode("utf-8")
