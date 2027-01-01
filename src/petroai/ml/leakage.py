"""Leakage and generalisation checks, run before any metric is presented as credible."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from petroai.data.quality import find_relations
from petroai.ml.pipeline import cross_validate
from petroai.ml.splitting import Strategy, make_folds, neighbour_leak_share

Severity = Literal["critical", "warning", "ok", "info"]
QUICK_MODEL = "Random Forest"
COMPUTED_COLUMNS = {
    "overbalance_psi",
    "hydrostatic_psi",
    "ecd_ppg",
    "flow_excess_pct",
    "mse_psi",
    "d_exponent",
}


@dataclass(frozen=True)
class Finding:
    severity: Severity
    check: str
    message: str


@dataclass
class LeakageReport:
    findings: list[Finding]
    random_r2: float | None
    honest_r2: float | None
    position_random_r2: float | None
    position_honest_r2: float | None
    neighbour_share_random: float
    neighbour_share_honest: float

    @property
    def credible(self) -> bool:
        return not any(f.severity == "critical" for f in self.findings)


def target_derived_features(frame: pd.DataFrame, target: str, features: list[str]) -> list[str]:
    """Features that are algebraically tied to the target or near-perfect copies of it."""
    cols = [target, *features]
    data = frame[cols].apply(pd.to_numeric, errors="coerce").dropna()
    varying = [c for c in cols if data[c].nunique() > 1]
    identical, relations = find_relations(data, varying)
    flagged = {b if a == target else a for a, b in identical if target in (a, b)}
    for rel in relations:
        parts = rel.replace("=", " ").replace("+", " ").replace("-", " ").split()
        if target not in parts:
            continue
        others = [p for p in parts if p != target and p in features]
        computed = [p for p in others if p in COMPUTED_COLUMNS]
        # Blame the column PETROAI calculated; measured inputs stay unless none is computed.
        flagged.update(computed or others)
    # Exact linear copies (e.g. constant - target) that the relation search does not cover.
    for c in features:
        if c in varying and c != target and c not in flagged:
            if abs(data[c].corr(data[target])) > 0.9999:
                flagged.add(c)
    return sorted(flagged)


def effect_features(
    frame: pd.DataFrame, target: str, features: list[str], min_flat_share: float = 0.3
) -> list[tuple[str, int, int]]:
    """Features that stay flat and only start changing just after the target changes.

    Such a feature is usually a consequence of the target (e.g. gas-cut mud density
    after a pressure step causes a kick), so it cannot predict the target in advance.
    Returns (feature, target change position, feature first-change position).
    """
    data = frame[[target, *features]].apply(pd.to_numeric, errors="coerce").dropna()
    y = data[target].to_numpy(float)
    n = len(y)
    if n < 20 or np.std(y) == 0:
        return []
    window = max(20, int(0.05 * n))
    steps = np.flatnonzero(np.abs(np.diff(y)) > 0.01 * np.std(y)) + 1
    found = []
    for col in features:
        x = data[col].to_numpy(float)
        tol = 1e-4 * max(1.0, abs(x[0]))
        moved = np.flatnonzero(np.abs(x - x[0]) > tol)
        if moved.size == 0 or moved[0] < min_flat_share * n:
            continue
        first = int(moved[0])
        hits = [int(c) for c in steps if 0 <= first - c <= window]
        if hits:
            found.append((col, hits[-1], first))
    return found


def unseen_target_share(y: np.ndarray, strategy: Strategy, n_splits: int) -> float:
    """Share of test rows whose target lies outside the training range (extrapolation)."""
    folds = make_folds(len(y), strategy, n_splits)
    outside = sum(
        int(((y[f.test] < y[f.train].min()) | (y[f.test] > y[f.train].max())).sum()) for f in folds
    )
    return outside / len(y)


def check_leakage(
    frame: pd.DataFrame,
    target: str,
    features: list[str],
    honest: Strategy = "block",
    n_splits: int = 5,
    position_column: str | None = None,
    groups: pd.Series | None = None,
) -> LeakageReport:
    findings: list[Finding] = []

    derived = target_derived_features(frame, target, features)
    if derived:
        findings.append(
            Finding(
                "critical",
                "Target-derived features",
                f"{', '.join(derived)} is calculated from the target (or is a "
                "copy of it). Remove it: the model would just reverse the "
                "formula.",
            )
        )

    for col, step, first in effect_features(frame, target, features):
        findings.append(
            Finding(
                "warning",
                "Possible effect feature",
                f"{col} is flat for the first {first:,} rows and only starts "
                f"changing {first - step} rows after the target changes (row "
                f"position {step:,}). It is probably a consequence of the "
                "target, not a predictor (e.g. gas-cut mud after a kick). "
                "Consider removing it.",
            )
        )

    random_run = cross_validate(frame, target, features, [QUICK_MODEL], "random", n_splits)
    honest_run = cross_validate(frame, target, features, [QUICK_MODEL], honest, n_splits, groups)
    r_rand, r_hon = random_run.results[0].overall.r2, honest_run.results[0].overall.r2
    gap = r_rand - r_hon
    if gap > 0.2:
        findings.append(
            Finding(
                "critical",
                "Random vs honest split",
                f"R² is {r_rand:.2f} with a random split but {r_hon:.2f} with "
                f"a {honest} split. The random score is inflated by neighbouring "
                "rows leaking into training; only the honest score is credible.",
            )
        )
    elif derived:
        findings.append(
            Finding(
                "warning",
                "Random vs honest split",
                f"Random R² {r_rand:.2f} vs {honest} R² {r_hon:.2f}. Both are "
                "inflated by the target-derived feature(s) above; re-run "
                "without them.",
            )
        )
    else:
        findings.append(
            Finding(
                "ok",
                "Random vs honest split",
                f"Random R² {r_rand:.2f} vs {honest} R² {r_hon:.2f}: no large gap.",
            )
        )

    pos_rand = pos_hon = None
    if position_column and position_column in frame and position_column != target:
        pr = cross_validate(frame, target, [position_column], [QUICK_MODEL], "random", n_splits)
        ph = cross_validate(
            frame, target, [position_column], [QUICK_MODEL], honest, n_splits, groups
        )
        pos_rand, pos_hon = pr.results[0].overall.r2, ph.results[0].overall.r2
        if pos_rand > 0.9:
            findings.append(
                Finding(
                    "critical" if position_column in features else "warning",
                    "Position as a proxy",
                    f"Using only {position_column}, a random split reaches R² "
                    f"{pos_rand:.2f} (honest split: {pos_hon:.2f}). The target is "
                    "largely a function of position, so any feature that tracks "
                    "position can memorise it.",
                )
            )

    share_rand = neighbour_leak_share(random_run.folds)
    share_hon = neighbour_leak_share(honest_run.folds)
    findings.append(
        Finding(
            "info",
            "Neighbouring rows",
            f"{share_rand:.0%} of test rows have a neighbouring row in training "
            f"with a random split, vs {share_hon:.1%} with a {honest} split.",
        )
    )

    if honest == "block":
        unseen = unseen_target_share(honest_run.y, "block", n_splits)
        if unseen > 0.2:
            findings.append(
                Finding(
                    "warning",
                    "Extrapolation",
                    f"{unseen:.0%} of test rows have target values outside the "
                    "range seen in training. Tree models cannot predict beyond "
                    "the training range; more data spanning these values is "
                    "needed.",
                )
            )

    if r_hon < 0.3:
        findings.append(
            Finding(
                "warning",
                "Generalisation",
                f"Honest R² of {r_hon:.2f}: the features do not predict the target "
                "on unseen depth intervals. Do not use this model for decisions.",
            )
        )
    return LeakageReport(findings, r_rand, r_hon, pos_rand, pos_hon, share_rand, share_hon)
