"""Dataset quality report. Read-only: nothing here changes the data."""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations, permutations
from typing import Literal

import numpy as np
import pandas as pd

from petroai.data.column_mapper import ColumnMatch
from petroai.data.schema import BY_CANONICAL
from petroai.units.conversions import conversion_factor

Severity = Literal["error", "warning", "info"]

OUTLIER_Z = 6.0  # robust z-score (median / MAD) threshold
MAX_OUTLIER_SHARE = 0.05  # above this share, the column has level shifts, not outliers
MAX_COLUMNS_FOR_DERIVED_CHECK = 40


@dataclass(frozen=True)
class Issue:
    severity: Severity
    code: str
    message: str
    columns: tuple[str, ...] = ()
    rows: tuple[int, ...] = ()


@dataclass
class QualityReport:
    n_rows: int
    n_columns: int
    missing: dict[str, int]
    duplicate_rows: list[int]
    constant_columns: list[str]
    identical_columns: list[tuple[str, str]]
    derived_columns: list[str]  # human-readable relations
    startup_rows: list[int]
    non_numeric_columns: list[str]
    outliers: dict[str, list[int]]
    level_shifts: dict[str, float]
    range_violations: dict[str, int]
    depth_column: str | None
    depth_monotonic: bool | None
    issues: list[Issue] = field(default_factory=list)

    @property
    def counts(self) -> dict[str, int]:
        return {
            s: sum(1 for i in self.issues if i.severity == s) for s in ("error", "warning", "info")
        }


NULL_CODES = (-999.25, -999.0, -9999.0, -99999.0)  # LAS / WITSML null values


def _numeric(df: pd.DataFrame) -> pd.DataFrame:
    return df.select_dtypes(include="number")


def find_startup_rows(num: pd.DataFrame, varying: list[str], min_zeros: int = 3) -> list[int]:
    """Rows with zeros in several columns that are otherwise (almost) never zero.

    Typical of a logger start-up or reset record: density, depth and bit size all 0.
    """
    rarely_zero = [c for c in varying if (num[c] == 0).mean() < 0.01]
    if len(rarely_zero) < min_zeros:
        return []
    unexpected = (num[rarely_zero] == 0).sum(axis=1)
    return [int(i) for i in num.index[unexpected >= min_zeros]]


def find_relations(num: pd.DataFrame, cols: list[str]) -> tuple[list[tuple[str, str]], list[str]]:
    """Identical columns, negated copies and a = b +/- c relations."""
    if len(cols) > MAX_COLUMNS_FOR_DERIVED_CHECK:
        return [], []
    data = {c: num[c].to_numpy(dtype=float) for c in cols}
    identical, derived = [], []

    def same(x: np.ndarray, y: np.ndarray) -> bool:
        return bool(np.allclose(x, y, rtol=1e-6, atol=1e-6, equal_nan=True))

    for a, b in combinations(cols, 2):
        if same(data[a], data[b]):
            identical.append((a, b))
        elif same(data[a], -data[b]):
            derived.append(f"{a} = -{b}")
    covered = {c for pair in identical for c in pair[1:]}
    usable = [c for c in cols if c not in covered]
    seen: set[frozenset[str]] = set()
    for a, b, c in permutations(usable, 3):
        key = frozenset((a, b, c))
        if key in seen:
            continue
        if b < c and same(data[a], data[b] + data[c]):
            derived.append(f"{a} = {b} + {c}")
            seen.add(key)
        elif same(data[a], data[b] - data[c]):
            derived.append(f"{a} = {b} - {c}")
            seen.add(key)
    return identical, derived


def group_identical(pairs: list[tuple[str, str]]) -> list[list[str]]:
    """Merge identical pairs into groups, e.g. (a,b),(b,c) -> [a,b,c]."""
    groups: list[set[str]] = []
    for a, b in pairs:
        hits = [g for g in groups if a in g or b in g]
        merged = {a, b}.union(*hits)
        groups = [g for g in groups if g not in hits] + [merged]
    return [sorted(g) for g in groups]


def find_outliers(
    num: pd.DataFrame, cols: list[str]
) -> tuple[dict[str, list[int]], dict[str, float]]:
    """Isolated outliers per column, and columns whose level shifts during the record."""
    result: dict[str, list[int]] = {}
    shifts: dict[str, float] = {}
    for c in cols:
        x = num[c]
        mad = (x - x.median()).abs().median()
        if mad == 0 or pd.isna(mad):
            continue
        z = 0.6745 * (x - x.median()) / mad
        idx = [int(i) for i in x.index[z.abs() > OUTLIER_Z]]
        if len(idx) > MAX_OUTLIER_SHARE * len(x):
            shifts[c] = len(idx) / len(x)
        elif idx:
            result[c] = idx
    return result, shifts


def build_report(df: pd.DataFrame, matches: list[ColumnMatch]) -> QualityReport:
    num = _numeric(df)
    issues: list[Issue] = []

    missing = {c: int(n) for c, n in df.isna().sum().items() if n}
    duplicates = [int(i) for i in df.index[df.duplicated(keep="first")]]
    constant = [c for c in df.columns if df[c].nunique(dropna=False) <= 1]
    varying = [c for c in num.columns if c not in constant]
    non_numeric = [c for c in df.columns if c not in num.columns]

    startup = find_startup_rows(num, varying)
    identical, derived = find_relations(num.drop(index=startup, errors="ignore"), varying)
    outliers, level_shifts = find_outliers(num.drop(index=startup, errors="ignore"), varying)

    by_original = {m.original: m for m in matches}
    range_violations: dict[str, int] = {}
    for c in num.columns:
        m = by_original.get(str(c))
        if not (m and m.canonical):
            continue
        spec = BY_CANONICAL[m.canonical]
        x = num[c].drop(index=startup, errors="ignore")
        x = x[~x.isin(NULL_CODES)]  # reported separately as null placeholders
        factor = 1.0
        if m.unit and spec.default_unit and m.unit != spec.default_unit:
            factor = conversion_factor(m.unit, spec.default_unit) or 0.0
        bad = 0
        if spec.valid_min is not None:  # zero is zero in every unit used here
            bad += int((x < spec.valid_min).sum())
        if spec.valid_max is not None and factor:
            bad += int((x * factor > spec.valid_max).sum())
        if bad:
            range_violations[str(c)] = bad

    depth_col = next(
        (m.original for m in matches if m.canonical in ("measured_depth", "bit_depth")), None
    )
    monotonic = None
    if depth_col is not None and depth_col in num.columns:
        depth = num[depth_col].drop(index=startup + duplicates, errors="ignore")
        monotonic = bool(depth.is_monotonic_increasing)

    nulls = {
        str(c): int(num[c].isin(NULL_CODES).sum())
        for c in num.columns
        if num[c].isin(NULL_CODES).any()
    }

    # --- Issues -----------------------------------------------------------------
    if nulls:
        issues.append(
            Issue(
                "warning",
                "null_codes",
                f"{len(nulls)} columns contain LAS/WITSML null placeholders (-999.25 and "
                "similar), which are not measurements: "
                + ", ".join(f"{c} ({n})" for c, n in list(nulls.items())[:8])
                + (" ..." if len(nulls) > 8 else "")
                + ". Analyses treat them as missing; the file is not changed",
                tuple(nulls),
            )
        )
    for c, n in missing.items():
        sev: Severity = "error" if n / len(df) > 0.2 else "warning"
        issues.append(Issue(sev, "missing", f"{c}: {n} missing values ({n / len(df):.1%})", (c,)))
    if duplicates:
        issues.append(
            Issue(
                "warning",
                "duplicates",
                f"{len(duplicates)} exact duplicate rows",
                rows=tuple(duplicates),
            )
        )
    if startup:
        issues.append(
            Issue(
                "warning",
                "startup_rows",
                f"{len(startup)} row(s) where most values are zero - likely a "
                "logger start-up or reset record",
                rows=tuple(startup),
            )
        )
    if constant:
        issues.append(
            Issue(
                "info",
                "constant",
                f"{len(constant)} constant columns carry no information: "
                + ", ".join(map(str, constant)),
                tuple(map(str, constant)),
            )
        )
    for group in group_identical(identical):
        issues.append(
            Issue("info", "identical", ", ".join(group) + " are identical copies", tuple(group))
        )
    for rel in derived:
        issues.append(
            Issue(
                "info",
                "derived",
                f"{rel} exactly - derived column; exclude from ML features "
                "together with its sources to avoid leakage",
            )
        )
    for c in non_numeric:
        issues.append(Issue("info", "non_numeric", f"{c} is not numeric", (c,)))
    for c, idx in outliers.items():
        issues.append(
            Issue(
                "warning",
                "outliers",
                f"{c}: {len(idx)} statistical outliers (robust z > {OUTLIER_Z:g}). "
                "They may be real events such as a kick - review, do not delete "
                "automatically",
                (c,),
                tuple(idx),
            )
        )
    if level_shifts:
        issues.append(
            Issue(
                "info",
                "level_shifts",
                "Values change level during the record in: "
                + ", ".join(level_shifts)
                + ". These are operating or formation "
                "changes (or events such as a kick), not outliers",
                tuple(level_shifts),
            )
        )
    for c, n in range_violations.items():
        issues.append(
            Issue(
                "error",
                "range",
                f"{c}: {n} values outside the physically plausible range for its assumed unit",
                (c,),
            )
        )
    unknown_units = [
        m.original
        for m in matches
        if m.canonical and m.unit is None and m.category not in ("Identity", "Time")
    ]
    if unknown_units:
        issues.append(
            Issue(
                "info",
                "unknown_units",
                "Units unknown for: " + ", ".join(unknown_units),
                tuple(unknown_units),
            )
        )
    assumed = [m.original for m in matches if m.unit_source == "assumed default"]
    if assumed:
        issues.append(
            Issue(
                "info",
                "assumed_units",
                f"{len(assumed)} units are assumed "
                "defaults, not stated in the file - confirm before calculations",
                tuple(assumed),
            )
        )
    if monotonic:
        issues.append(
            Issue(
                "info",
                "sequential",
                f"{depth_col} increases row by row: this "
                "is sequential data. ML must use depth- or time-block splits, "
                "not random splits",
                (str(depth_col),),
            )
        )

    return QualityReport(
        n_rows=len(df),
        n_columns=df.shape[1],
        missing=missing,
        duplicate_rows=duplicates,
        constant_columns=[str(c) for c in constant],
        identical_columns=identical,
        derived_columns=derived,
        startup_rows=startup,
        non_numeric_columns=[str(c) for c in non_numeric],
        outliers=outliers,
        level_shifts=level_shifts,
        range_violations=range_violations,
        depth_column=depth_col,
        depth_monotonic=monotonic,
        issues=issues,
    )
