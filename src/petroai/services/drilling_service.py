"""Drilling service: run the analysis for a stored dataset and explain it with Claude."""

from __future__ import annotations

from collections.abc import Iterator

from petroai.ai.client import ChatMessage, ClaudeClient
from petroai.ai.context_builder import drilling_context
from petroai.ai.prompts_loader import load_prompt
from petroai.analytics.drilling_analysis import DrillingAnalysis, Thresholds, analyse
from petroai.services.dataset_service import DatasetService

SIMULATOR_HINT = (
    "The dataset appears to be drilling-simulator output (constant pump "
    "settings, stepped formation pressures)."
)


class DrillingService:
    def __init__(self, datasets: DatasetService) -> None:
        self._datasets = datasets

    def analyse(
        self, dataset_id: int, version: int | None = None, thresholds: Thresholds | None = None
    ) -> DrillingAnalysis:
        profile = self._datasets.profile(dataset_id, version)
        analysis = analyse(profile.frame, profile.matches, thresholds)
        analysis.excluded_rows = profile.report.startup_rows + profile.report.duplicate_rows
        if profile.report.startup_rows or profile.report.duplicate_rows:
            analysis.notes.append(
                "This version still contains start-up or duplicate rows; results may be "
                "affected. Create a cleaned version on the Data Upload page."
            )
        return analysis

    @staticmethod
    def explain(
        client: ClaudeClient, analysis: DrillingAnalysis, dataset_name: str, simulator: bool = False
    ) -> Iterator[str]:
        context = drilling_context(analysis, dataset_name, SIMULATOR_HINT if simulator else None)
        system = load_prompt() + "\n\n" + load_prompt("drilling_interpretation_v1")
        question = ChatMessage("user", "Interpret this drilling analysis.\n\n" + context)
        return client.stream([question], system)
