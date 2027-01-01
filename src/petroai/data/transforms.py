"""Cleaning steps. Each returns a NEW DataFrame plus a log entry; input is never changed.

Outliers are deliberately never offered for automatic removal: in drilling data an
outlier is often the event you are looking for.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import pandas as pd

from petroai.data.quality import QualityReport


@dataclass(frozen=True)
class CleaningStep:
    code: str
    title: str
    detail: str
    recommended: bool


@dataclass(frozen=True)
class AppliedStep:
    code: str
    title: str
    rows_before: int
    rows_after: int
    columns_removed: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def propose_steps(report: QualityReport) -> list[CleaningStep]:
    steps: list[CleaningStep] = []
    if report.startup_rows:
        steps.append(
            CleaningStep(
                "drop_startup_rows",
                "Remove start-up / zero rows",
                f"Rows {report.startup_rows[:10]}",
                True,
            )
        )
    if report.duplicate_rows:
        steps.append(
            CleaningStep(
                "drop_duplicates",
                "Remove exact duplicate rows",
                f"{len(report.duplicate_rows)} rows",
                True,
            )
        )
    if report.identical_columns:
        cols = sorted({b for _, b in report.identical_columns})
        steps.append(
            CleaningStep(
                "drop_identical_columns", "Remove identical copy columns", ", ".join(cols), True
            )
        )
    if report.constant_columns:
        steps.append(
            CleaningStep(
                "drop_constant_columns",
                "Remove constant columns",
                ", ".join(report.constant_columns),
                False,
            )
        )
    return steps


def apply_steps(
    df: pd.DataFrame, report: QualityReport, codes: list[str]
) -> tuple[pd.DataFrame, list[AppliedStep]]:
    out = df.copy()
    log: list[AppliedStep] = []

    def record(code: str, title: str, before: int, removed: tuple[str, ...] = ()) -> None:
        log.append(AppliedStep(code, title, before, len(out), removed))

    # Fixed order so results are reproducible regardless of selection order.
    if "drop_startup_rows" in codes and report.startup_rows:
        before = len(out)
        out = out.drop(index=[i for i in report.startup_rows if i in out.index])
        record("drop_startup_rows", "Removed start-up / zero rows", before)
    if "drop_duplicates" in codes:
        before = len(out)
        out = out.drop_duplicates(keep="first")
        record("drop_duplicates", "Removed exact duplicate rows", before)
    if "drop_identical_columns" in codes and report.identical_columns:
        cols = tuple(sorted({b for _, b in report.identical_columns if b in out.columns}))
        out = out.drop(columns=list(cols))
        record("drop_identical_columns", "Removed identical copy columns", len(out), cols)
    if "drop_constant_columns" in codes and report.constant_columns:
        cols = tuple(c for c in report.constant_columns if c in out.columns)
        out = out.drop(columns=list(cols))
        record("drop_constant_columns", "Removed constant columns", len(out), cols)
    return out.reset_index(drop=True), log
