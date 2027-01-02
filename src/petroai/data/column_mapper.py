"""Automatic column identification.

Each uploaded column is matched to a known ``ColumnSpec`` by exact alias, by a unit
written in the header (e.g. ``ROP (ft/hr)``), or by close spelling. The match level
and the source of the unit are always reported, so nothing is silently assumed.
"""

from __future__ import annotations

import difflib
import re
from dataclasses import dataclass
from typing import Literal

import pandas as pd

from petroai.data.schema import SPECS, ColumnSpec

MatchLevel = Literal["exact", "fuzzy", "none"]
UnitSource = Literal["header", "inferred from values", "assumed default", "unknown"]

_UNIT_IN_HEADER = re.compile(r"[\(\[]\s*([^\)\]]+?)\s*[\)\]]\s*$")
_ALIAS_INDEX: dict[str, ColumnSpec] = {a: s for s in SPECS for a in s.aliases}
FUZZY_CUTOFF = 0.84
# Known public-data conventions: Equinor Volve daily production volumes are in Sm3.
ALIAS_UNITS = {"boreoilvol": "Sm3/d", "boregasvol": "Sm3/d", "borewatvol": "Sm3/d"}


@dataclass(frozen=True)
class ColumnMatch:
    original: str
    canonical: str | None
    label: str | None
    category: str | None
    match: MatchLevel
    unit: str | None
    unit_source: UnitSource
    note: str = ""


def normalise(name: str) -> str:
    """Lowercase, drop any unit in brackets, keep letters and digits only."""
    name = _UNIT_IN_HEADER.sub("", str(name))
    return re.sub(r"[^a-z0-9]", "", name.lower())


def _header_unit(name: str) -> str | None:
    found = _UNIT_IN_HEADER.search(str(name))
    return found.group(1) if found else None


def _infer_density_unit(values: pd.Series) -> tuple[str | None, str]:
    """Density unit from magnitude: ppg ~6-25, lb/ft3 ~45-190, sg ~0.7-3."""
    median = pd.to_numeric(values, errors="coerce").replace(0, pd.NA).dropna().median()
    if pd.isna(median):
        return None, ""
    if 0.7 <= median <= 3.0:
        return "sg", f"median {median:.2f} fits specific gravity"
    if 6 <= median <= 25:
        return "ppg", f"median {median:.2f} fits ppg"
    if 45 <= median <= 190:
        return "lb/ft3", f"median {median:.1f} fits lb/ft3 (= {median / 7.4805:.2f} ppg)"
    return None, f"median {median:.2f} does not fit a known density unit"


def match_column(name: str, values: pd.Series | None = None) -> ColumnMatch:
    key = normalise(name)
    spec = _ALIAS_INDEX.get(key)
    level: MatchLevel = "exact" if spec else "none"
    if spec is None and key:
        close = difflib.get_close_matches(key, _ALIAS_INDEX, n=1, cutoff=FUZZY_CUTOFF)
        if close:
            spec, level = _ALIAS_INDEX[close[0]], "fuzzy"

    if spec is None:
        return ColumnMatch(
            name,
            None,
            None,
            None,
            "none",
            _header_unit(name),
            "header" if _header_unit(name) else "unknown",
            "Not recognised; please map manually if needed",
        )

    unit, source, note = _header_unit(name), "header", ""
    if (
        unit is None
        and spec.category == "Mud"
        and "density" in spec.canonical
        and values is not None
    ):
        unit, note = _infer_density_unit(values)
        source = "inferred from values" if unit else "unknown"
    if unit is None and key in ALIAS_UNITS:
        unit, source = ALIAS_UNITS[key], "assumed default"
        note = "Volve naming convention (daily Sm3)"
    if unit is None and source != "inferred from values":
        unit = spec.default_unit
        source = "assumed default" if unit else "unknown"
    if level == "fuzzy":
        note = (note + "; " if note else "") + "matched by similar spelling - please confirm"
    return ColumnMatch(name, spec.canonical, spec.label, spec.category, level, unit, source, note)  # type: ignore[arg-type]


def map_columns(df: pd.DataFrame) -> list[ColumnMatch]:
    """Match every column. A canonical name is assigned to at most one column."""
    matches = [match_column(str(c), df[c]) for c in df.columns]
    # Exact alias matches claim their canonical name first, so a fuzzy look-alike earlier
    # in the file (e.g. ROP5) cannot take the slot of the real column (ROP).
    exact = {m.canonical for m in matches if m.canonical and m.match == "exact"}
    seen: set[str] = set()
    result: list[ColumnMatch] = []
    for m in matches:
        if m.canonical and m.match == "fuzzy" and m.canonical in exact:
            m = ColumnMatch(
                m.original,
                None,
                None,
                None,
                "none",
                m.unit,
                m.unit_source,
                f"Looks similar to '{m.label}', but another column matches it exactly",
            )
        elif m.canonical and m.canonical in seen:
            m = ColumnMatch(
                m.original,
                None,
                None,
                None,
                "none",
                m.unit,
                m.unit_source,
                f"Also looks like '{m.label}', already matched to another column",
            )
        elif m.canonical:
            seen.add(m.canonical)
        result.append(m)
    return result


def matches_to_frame(matches: list[ColumnMatch]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "Column": m.original,
                "Identified as": m.label or "-",
                "Category": m.category or "-",
                "Match": m.match,
                "Unit": m.unit or "-",
                "Unit source": m.unit_source,
                "Note": m.note,
            }
            for m in matches
        ]
    )
