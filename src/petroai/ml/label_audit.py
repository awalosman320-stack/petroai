"""Kick label audit.

Supervised kick classification is only allowed when labels are trustworthy:
they must come from the source data (not be derived from the same signals the model
would learn from), cover several independent events, be reasonably balanced, agree
with the physical indicators, and be confirmed by the user.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from petroai.analytics.drilling_analysis import DrillingAnalysis

MIN_INDEPENDENT_EVENTS = 5
MERGE_GAP_ROWS = 20
LABEL_NAME = re.compile(r"kick|influx|label|event|target|class|anomal", re.IGNORECASE)
_TRUE = {"1", "true", "yes", "y", "kick", "t"}
_FALSE = {"0", "false", "no", "n", "normal", "f"}


@dataclass
class LabelAudit:
    source: str  # "file", "derived" or "none"
    column: str | None
    n_rows: int
    positives: int
    independent_events: int
    event_ranges: list[tuple[int, int]]
    agreement_positive: float | None  # share of labelled rows with a flow/pit indicator
    agreement_indicator: float | None  # share of indicator rows that are labelled positive
    issues: list[str] = field(default_factory=list)

    @property
    def positive_share(self) -> float:
        return self.positives / self.n_rows if self.n_rows else 0.0

    @property
    def eligible(self) -> bool:
        """Whether labels may be used for supervised training (user must still confirm)."""
        return self.source == "file" and not self.issues


def candidate_label_columns(frame: pd.DataFrame) -> list[str]:
    """Columns that look like binary labels, by name or by values."""
    found = []
    for col in frame.columns:
        values = {str(v).strip().lower() for v in frame[col].dropna().unique()[:10]}
        binary = 0 < len(values) <= 2 and values <= (_TRUE | _FALSE)
        if binary or (LABEL_NAME.search(str(col)) and frame[col].nunique() <= 10):
            found.append(str(col))
    return found


def to_binary(series: pd.Series) -> pd.Series:
    def convert(v: object) -> float:
        text = str(v).strip().lower()
        if text in _TRUE:
            return 1.0
        if text in _FALSE:
            return 0.0
        try:
            return 1.0 if float(text) > 0 else 0.0
        except ValueError:
            return np.nan

    return series.map(convert)


def positive_events(labels: pd.Series, merge_gap: int = MERGE_GAP_ROWS) -> list[tuple[int, int]]:
    """Contiguous positive runs (row positions), merging runs separated by small gaps."""
    flags = labels.fillna(0).to_numpy() > 0
    runs: list[list[int]] = []
    for pos, flag in enumerate(flags):
        if not flag:
            continue
        if runs and pos - runs[-1][1] <= merge_gap:
            runs[-1][1] = pos
        else:
            runs.append([pos, pos])
    return [(a, b) for a, b in runs]


def indicator_mask(analysis: DrillingAnalysis) -> pd.Series:
    """Rows covered by a primary kick indicator (flow-out excess or pit gain)."""
    mask = pd.Series(False, index=analysis.data.index)
    for e in analysis.events:
        if e.kind in ("flow_excess", "pit_gain"):
            mask.loc[e.start_row : e.end_row] = True
    return mask


def derive_labels(analysis: DrillingAnalysis) -> pd.Series:
    """Label rows inside 'attention' alerts. DERIVED: never valid for supervised training."""
    labels = pd.Series(0.0, index=analysis.data.index, name="derived_influx_indicator")
    for alert in analysis.alerts:
        if alert.level == "attention":
            labels.loc[alert.start_row : alert.end_row] = 1.0
    return labels


def audit(
    labels: pd.Series | None, analysis: DrillingAnalysis, source: str, column: str | None = None
) -> LabelAudit:
    n = len(analysis.data)
    if labels is None:
        return LabelAudit(
            "none",
            None,
            n,
            0,
            0,
            [],
            None,
            None,
            [
                "No label column found in the file. Supervised kick "
                "classification is not possible without verified labels."
            ],
        )
    labels = labels.reindex(analysis.data.index)
    issues: list[str] = []
    missing = int(labels.isna().sum())
    if missing:
        issues.append(f"{missing} rows have no usable label value.")
    positives = int((labels > 0).sum())
    events = positive_events(labels)
    indicators = indicator_mask(analysis)
    pos_mask = labels.fillna(0) > 0
    agree_pos = float(indicators[pos_mask].mean()) if positives else None
    agree_ind = float(pos_mask[indicators].mean()) if indicators.any() else None

    if source == "derived":
        issues.append(
            "Labels are derived from PETROAI's own flow and pit indicators. A model "
            "trained on them would only relearn those rules (circular leakage). Use "
            "them to review events, not to train."
        )
    if positives == 0:
        issues.append("No positive (kick) rows.")
    elif len(events) < MIN_INDEPENDENT_EVENTS:
        issues.append(
            f"Only {len(events)} independent positive event(s); at least "
            f"{MIN_INDEPENDENT_EVENTS} are needed so that held-out folds contain "
            "events the model never saw."
        )
    share = positives / n if n else 0
    if positives and not 0.01 <= share <= 0.99:
        issues.append(f"Positive share is {share:.1%}: too imbalanced for reliable training.")
    if agree_pos is not None and agree_pos < 0.5:
        issues.append(
            f"Only {agree_pos:.0%} of labelled kick rows show a flow-out or pit-gain "
            "indicator. Check how the labels were made."
        )
    return LabelAudit(
        source, column, n, positives, len(events), events, agree_pos, agree_ind, issues
    )
