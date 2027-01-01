"""Formation pressure service: profile, ML prediction with leakage checks, label audit."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from petroai.analytics.drilling_analysis import COMPUTED_COLUMNS, DrillingAnalysis
from petroai.analytics.pressure_analysis import PressureProfile, pressure_profile
from petroai.ml import label_audit
from petroai.ml.leakage import LeakageReport, check_leakage
from petroai.ml.persistence import save_model
from petroai.ml.pipeline import (
    ClassificationResult,
    ModelResult,
    TrainingRun,
    classify_cv,
    cross_validate,
)
from petroai.ml.splitting import Strategy
from petroai.services.dataset_service import DatasetService
from petroai.services.drilling_service import DrillingService

POSITION_COLUMNS = ("measured_depth", "bit_depth", "bit_tvd")


@dataclass
class PressureWorkspace:
    analysis: DrillingAnalysis
    frame: pd.DataFrame  # the dataset version as stored (for label columns)
    profile: PressureProfile | None


class PressureService:
    def __init__(self, datasets: DatasetService) -> None:
        self._datasets = datasets
        self._drilling = DrillingService(datasets)

    def workspace(self, dataset_id: int, version: int | None = None) -> PressureWorkspace:
        analysis = self._drilling.analyse(dataset_id, version)
        frame = self._datasets.load(dataset_id, version)
        clean = analysis.data.drop(index=analysis.excluded_rows, errors="ignore")
        return PressureWorkspace(analysis, frame, pressure_profile(clean))

    @staticmethod
    def ml_data(ws: PressureWorkspace) -> pd.DataFrame:
        return ws.analysis.data.drop(index=ws.analysis.excluded_rows, errors="ignore")

    @staticmethod
    def candidate_targets(ws: PressureWorkspace) -> list[str]:
        data = PressureService.ml_data(ws)
        preferred = [c for c in ("formation_pressure", "bottomhole_pressure") if c in data]
        return preferred + [
            c
            for c in data.columns
            if c not in preferred and c not in COMPUTED_COLUMNS and data[c].nunique() > 1
        ]

    @staticmethod
    def default_features(ws: PressureWorkspace, target: str) -> list[str]:
        """Measured, varying, non-duplicate columns; excludes the target, computed columns
        and position columns (which act as proxies for depth-stepped targets)."""
        data = PressureService.ml_data(ws)
        chosen: list[str] = []
        for c in data.columns:
            if c == target or c in COMPUTED_COLUMNS or c in POSITION_COLUMNS:
                continue
            if data[c].nunique() <= 1 or any(data[c].equals(data[k]) for k in chosen):
                continue
            chosen.append(c)
        return chosen

    @staticmethod
    def position_column(ws: PressureWorkspace) -> str | None:
        return next((c for c in POSITION_COLUMNS if c in ws.analysis.data), None)

    def train(
        self,
        ws: PressureWorkspace,
        target: str,
        features: list[str],
        models: list[str],
        strategy: Strategy,
        n_splits: int,
    ) -> tuple[TrainingRun, LeakageReport]:
        data = self.ml_data(ws)
        honest: Strategy = "block" if strategy == "random" else strategy
        report = check_leakage(
            data, target, features, honest, n_splits, position_column=self.position_column(ws)
        )
        run = cross_validate(data, target, features, models, strategy, n_splits)
        return run, report

    @staticmethod
    def save(
        run: TrainingRun,
        result: ModelResult,
        report: LeakageReport,
        models_dir: Path,
        dataset: dict[str, object],
    ) -> Path:
        return save_model(run, result, models_dir, dataset, report.credible)

    @staticmethod
    def audit_labels(ws: PressureWorkspace, column: str | None) -> label_audit.LabelAudit:
        if column is None:
            return label_audit.audit(None, ws.analysis, "none")
        if column == "__derived__":
            return label_audit.audit(
                label_audit.derive_labels(ws.analysis),
                ws.analysis,
                "derived",
                "derived_influx_indicator",
            )
        labels = label_audit.to_binary(ws.frame[column])
        return label_audit.audit(labels, ws.analysis, "file", column)

    def classify(
        self, ws: PressureWorkspace, column: str, features: list[str]
    ) -> ClassificationResult:
        audit = self.audit_labels(ws, column)
        if not audit.eligible:
            raise ValueError("Labels did not pass the audit; classification is blocked.")
        labels = label_audit.to_binary(ws.frame[column]).reindex(ws.analysis.data.index)
        return classify_cv(ws.analysis.data, labels, features, audit.event_ranges)
