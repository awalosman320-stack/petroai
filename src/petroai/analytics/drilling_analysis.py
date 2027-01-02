"""Drilling data analysis and rule-based indicator detection.

Everything here is an *indicator*: a pattern consistent with a drilling event.
Nothing here confirms a kick or any other operational event.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from petroai.data.column_mapper import ColumnMatch
from petroai.data.quality import NULL_CODES
from petroai.data.schema import BY_CANONICAL
from petroai.engineering.drilling.equations import (
    d_exponent_series,
    hydrostatic_series,
    mse_series,
)
from petroai.units.conversions import conversion_factor, density_to_ppg

# Canonical columns used by this module, in display order.
DRILLING_COLUMNS = (
    "measured_depth",
    "bit_depth",
    "bit_tvd",
    "rop",
    "wob",
    "rpm",
    "torque",
    "hook_load",
    "bit_size",
    "mud_density",
    "mud_density_out",
    "flow_in",
    "flow_out",
    "flow_out_pct",
    "spp",
    "pit_gain",
    "pit_volume",
    "bottomhole_pressure",
    "formation_pressure",
    "casing_pressure",
)


@dataclass(frozen=True)
class Thresholds:
    baseline_rows: int = 50  # window for the "normal" reference level (lagged one window)
    min_rows: int = 5  # an indicator must persist at least this many rows
    rop_break_ratio: float = 2.0  # ROP >= 2 x baseline
    flow_excess_pct: float = 5.0  # (flow out - flow in) / flow in, percentage points
    pit_gain_bbl: float = 1.0  # rise above baseline, in the pit-gain column's unit
    spp_drop_pct: float = 5.0  # standpipe pressure below baseline by this percentage
    paddle_rise_pts: float = 5.0  # flow-out paddle above baseline, percentage points
    pump_change_pct: float = 5.0  # flow-in change that explains a paddle rise


@dataclass(frozen=True)
class Capability:
    name: str
    available: bool
    needs: tuple[str, ...]
    reason: str = ""


@dataclass(frozen=True)
class IndicatorEvent:
    kind: str
    title: str
    start_row: int
    end_row: int
    start_depth: float | None
    end_depth: float | None
    peak: float
    peak_label: str
    n_rows: int
    meaning: str


@dataclass(frozen=True)
class Alert:
    level: str  # "attention" or "monitor"
    message: str
    start_row: int
    end_row: int
    depth: float | None


@dataclass
class DrillingAnalysis:
    data: pd.DataFrame  # canonical columns + derived series, original row index
    units: dict[str, str]
    unit_sources: dict[str, str]
    capabilities: list[Capability]
    events: list[IndicatorEvent]
    alerts: list[Alert]
    thresholds: Thresholds
    notes: list[str] = field(default_factory=list)
    excluded_rows: list[int] = field(default_factory=list)  # start-up / duplicate rows

    @property
    def depth_column(self) -> str | None:
        return next((c for c in ("measured_depth", "bit_depth", "bit_tvd") if c in self.data), None)


# --- Preparation ------------------------------------------------------------------------


def prepare(
    frame: pd.DataFrame, matches: list[ColumnMatch]
) -> tuple[pd.DataFrame, dict[str, str], dict[str, str], list[str]]:
    """Select recognised drilling columns under canonical names, in field units.

    Works on a copy: null placeholders (-999.25 ...) and physically impossible values
    become missing in the analysis copy only, and every conversion is written to notes.
    The uploaded data is never changed.
    """
    data = pd.DataFrame(index=frame.index)
    units: dict[str, str] = {}
    sources: dict[str, str] = {}
    notes: list[str] = []
    for m in matches:
        if not (m.canonical in DRILLING_COLUMNS and m.original in frame):
            continue
        x = pd.to_numeric(frame[m.original], errors="coerce")
        unit = m.unit or "unknown"
        spec = BY_CANONICAL[m.canonical]
        n_null = int(x.isin(NULL_CODES).sum())
        if n_null:
            x = x.mask(x.isin(NULL_CODES))
            notes.append(
                f"{m.original}: {n_null} null placeholder values (e.g. -999.25) treated as missing."
            )
        if (
            "density" not in m.canonical
            and unit not in ("unknown", spec.default_unit)
            and spec.default_unit
        ):
            factor = conversion_factor(unit, spec.default_unit)
            if factor is not None:
                x = x * factor
                notes.append(
                    f"{m.original}: converted from {unit} to {spec.default_unit} "
                    f"(x {factor:.6g}) for the engineering equations."
                )
                unit = spec.default_unit
        bad = pd.Series(False, index=x.index)
        if spec.valid_min is not None:  # zero is zero in every unit used here
            bad |= x < spec.valid_min
        if spec.valid_max is not None and unit == spec.default_unit:
            bad |= x > spec.valid_max
        if int(bad.sum()):
            x = x.mask(bad)
            notes.append(
                f"{m.original}: {int(bad.sum())} physically impossible values "
                "(outside the plausible range) treated as missing."
            )
        data[m.canonical] = x
        units[m.canonical] = unit
        sources[m.canonical] = m.unit_source
    for col in ("mud_density", "mud_density_out"):
        if col in data and units[col] not in ("unknown", "ppg"):
            original = units[col]
            data[col] = data[col].map(lambda v, o=original: density_to_ppg(v, o))
            units[col] = "ppg"
            notes.append(f"{col.replace('_', ' ').capitalize()} converted from {original} to ppg.")
    return data, units, sources, notes


def capabilities(data: pd.DataFrame) -> list[Capability]:
    def cap(name: str, needs: tuple[str, ...], any_of: bool = False) -> Capability:
        have = [n for n in needs if n in data and data[n].notna().any()]
        ok = bool(have) if any_of else len(have) == len(needs)
        missing = [n for n in needs if n not in have]
        reason = "" if ok else "missing: " + ", ".join(missing)
        return Capability(name, ok, needs, reason)

    return [
        cap("Drilling break (ROP)", ("rop",)),
        cap("Flow-out excess", ("flow_in", "flow_out")),
        cap("Flow-out paddle rise", ("flow_out_pct",)),
        cap("Pit gain", ("pit_gain", "pit_volume"), any_of=True),
        cap("Standpipe pressure drop", ("spp",)),
        cap("Underbalance check", ("formation_pressure", "bottomhole_pressure")),
        cap("Hydrostatic pressure", ("mud_density", "bit_tvd")),
        cap("ECD from bottomhole pressure", ("bottomhole_pressure", "bit_tvd")),
        cap("Mechanical specific energy", ("wob", "bit_size", "torque", "rpm", "rop")),
        cap("d-exponent", ("rop", "rpm", "wob", "bit_size")),
    ]


def add_derived(data: pd.DataFrame, caps: list[Capability]) -> pd.DataFrame:
    out = data.copy()
    ok = {c.name for c in caps if c.available}
    if "Flow-out excess" in ok:
        with np.errstate(divide="ignore", invalid="ignore"):
            out["flow_excess_pct"] = 100 * (out["flow_out"] - out["flow_in"]) / out["flow_in"]
    if "Underbalance check" in ok:
        out["overbalance_psi"] = out["bottomhole_pressure"] - out["formation_pressure"]
    if "Hydrostatic pressure" in ok:
        out["hydrostatic_psi"] = hydrostatic_series(out["mud_density"], out["bit_tvd"])
    if "ECD from bottomhole pressure" in ok:
        with np.errstate(divide="ignore", invalid="ignore"):
            ecd = out["bottomhole_pressure"] / (0.052 * out["bit_tvd"])
        out["ecd_ppg"] = ecd.where(out["bit_tvd"] > 0)
    if "Mechanical specific energy" in ok:
        out["mse_psi"] = mse_series(
            out["wob"], out["bit_size"], out["torque"], out["rpm"], out["rop"]
        )
    if "d-exponent" in ok:
        out["d_exponent"] = d_exponent_series(out["rop"], out["rpm"], out["wob"], out["bit_size"])
    return out


# --- Detection --------------------------------------------------------------------------


def detect_excursions(
    x: pd.Series, mode: str, threshold: float, window: int, min_rows: int
) -> list[tuple[int, int, float]]:
    """Find sustained departures from a lagged baseline.

    mode: "rise_abs" (x - ref >= thr), "rise_ratio" (x / ref >= thr),
          "drop_pct" (100 (ref - x) / ref >= thr).
    The reference is frozen at onset, so a long event is not absorbed by the baseline.
    The event ends when the departure falls below half the threshold.
    Returns (start position, end position, peak departure) in row positions.
    """
    values = x.to_numpy(dtype=float)
    # Reference = median of an earlier window that ends `window` rows back, so a gradual
    # change (e.g. a slow SPP decline) is compared with conditions before it began.
    ref = x.rolling(window, min_periods=max(3, window // 2)).median().shift(window).to_numpy()
    n = len(values)

    def departure(v: float, r: float) -> float:
        if np.isnan(v) or np.isnan(r):
            return np.nan
        if mode == "rise_abs":
            return v - r
        if mode == "rise_ratio":
            return v / r if r > 0 else np.nan
        if mode == "drop_pct":
            return 100 * (r - v) / r if r > 0 else np.nan
        raise ValueError(mode)

    end_level = threshold * 0.5 if mode != "rise_ratio" else 1 + (threshold - 1) * 0.5
    events: list[tuple[int, int, float]] = []
    i = 0
    while i < n:
        dep = departure(values[i], ref[i])
        if not np.isnan(dep) and dep >= threshold:
            frozen = ref[i]
            j, peak = i, dep
            while j < n:
                d = departure(values[j], frozen)
                if np.isnan(d) or d < end_level:
                    break
                peak = max(peak, d)
                j += 1
            if j - i >= min_rows:
                events.append((i, j - 1, float(peak)))
                i = j
                continue
        i += 1
    return events


def _runs(mask: np.ndarray, min_rows: int) -> list[tuple[int, int]]:
    runs, start = [], None
    for pos, flag in enumerate(np.append(mask, False)):
        if flag and start is None:
            start = pos
        elif not flag and start is not None:
            if pos - start >= min_rows:
                runs.append((start, pos - 1))
            start = None
    return runs


def detect_indicators(
    data: pd.DataFrame, caps: list[Capability], t: Thresholds
) -> list[IndicatorEvent]:
    ok = {c.name for c in caps if c.available}
    depth_col = next((c for c in ("measured_depth", "bit_depth", "bit_tvd") if c in data), None)
    index = data.index.to_numpy()

    def depth_at(pos: int) -> float | None:
        return None if depth_col is None else float(data[depth_col].iloc[pos])

    def make(
        kind: str, title: str, s: int, e: int, peak: float, label: str, meaning: str
    ) -> IndicatorEvent:
        return IndicatorEvent(
            kind,
            title,
            int(index[s]),
            int(index[e]),
            depth_at(s),
            depth_at(e),
            peak,
            label,
            e - s + 1,
            meaning,
        )

    events: list[IndicatorEvent] = []
    if "Drilling break (ROP)" in ok:
        for s, e, p in detect_excursions(
            data["rop"], "rise_ratio", t.rop_break_ratio, t.baseline_rows, t.min_rows
        ):
            events.append(
                make(
                    "drilling_break",
                    "Drilling break",
                    s,
                    e,
                    p,
                    f"ROP up to {p:.1f} x baseline",
                    "Faster drilling can mean a softer or more porous formation, "
                    "or reduced overbalance as pore pressure rises.",
                )
            )
    if "Flow-out excess" in ok:
        for s, e, p in detect_excursions(
            data["flow_excess_pct"], "rise_abs", t.flow_excess_pct, t.baseline_rows, t.min_rows
        ):
            events.append(
                make(
                    "flow_excess",
                    "Flow-out exceeds flow-in",
                    s,
                    e,
                    p,
                    f"up to {p:.1f} percentage points above baseline",
                    "More fluid returning than pumped is a primary kick "
                    "indicator; also check for sensor drift or pump changes.",
                )
            )
    if "Flow-out paddle rise" in ok and "Flow-out excess" not in ok:
        pumps = data["flow_in"] if "flow_in" in data else None
        for s, e, p in detect_excursions(
            data["flow_out_pct"], "rise_abs", t.paddle_rise_pts, t.baseline_rows, t.min_rows
        ):
            if pumps is not None:
                before = pumps.iloc[max(0, s - t.baseline_rows) : s].median()
                during = pumps.iloc[s : e + 1].median()
                if before and abs(during - before) / abs(before) * 100 >= t.pump_change_pct:
                    continue  # the pumps changed; a paddle rise is expected
            events.append(
                make(
                    "flow_excess",
                    "Flow-out (paddle) rise with steady pumps",
                    s,
                    e,
                    p,
                    f"up to {p:.1f} percentage points above baseline",
                    "Return flow rising while flow in is steady is a primary kick "
                    "indicator; also check for paddle fouling or sensor drift.",
                )
            )
    if "Pit gain" in ok:
        pit_col = (
            "pit_gain" if "pit_gain" in data and data["pit_gain"].notna().any() else "pit_volume"
        )
        for s, e, p in detect_excursions(
            data[pit_col], "rise_abs", t.pit_gain_bbl, t.baseline_rows, t.min_rows
        ):
            events.append(
                make(
                    "pit_gain",
                    "Pit volume gain",
                    s,
                    e,
                    p,
                    f"up to {p:.1f} above baseline",
                    "An unexplained pit gain is a primary kick indicator; "
                    "also check for surface transfers or mud additions.",
                )
            )
    if "Standpipe pressure drop" in ok:
        for s, e, p in detect_excursions(
            data["spp"], "drop_pct", t.spp_drop_pct, t.baseline_rows, t.min_rows
        ):
            events.append(
                make(
                    "spp_drop",
                    "Standpipe pressure drop",
                    s,
                    e,
                    p,
                    f"up to {p:.1f}% below baseline",
                    "Can accompany lighter influx fluid in the annulus; also "
                    "caused by washouts or pump changes.",
                )
            )
    if "Underbalance check" in ok:
        mask = (data["overbalance_psi"] < 0).to_numpy()
        for s, e in _runs(mask, t.min_rows):
            worst = float(-data["overbalance_psi"].iloc[s : e + 1].min())
            events.append(
                make(
                    "underbalance",
                    "Formation pressure above wellbore pressure",
                    s,
                    e,
                    worst,
                    f"up to {worst:,.0f} psi underbalanced",
                    "Formation pressure is rarely measured while drilling; this "
                    "is available here because the data includes it.",
                )
            )
    return sorted(events, key=lambda ev: ev.start_row)


def build_alerts(events: list[IndicatorEvent]) -> list[Alert]:
    """Combine indicators that overlap in time into higher-level alerts."""
    primary = [e for e in events if e.kind in ("flow_excess", "pit_gain")]
    alerts: list[Alert] = []
    for a in primary:
        partners = [
            b
            for b in events
            if b is not a
            and b.kind != a.kind
            and b.kind in ("flow_excess", "pit_gain", "spp_drop")
            and b.start_row <= a.end_row
            and a.start_row <= b.end_row
        ]
        if partners and a.kind == "flow_excess":
            kinds = ", ".join(sorted({p.title.lower() for p in partners}))
            alerts.append(
                Alert(
                    "attention",
                    f"Concurrent primary kick indicators: flow-out excess with {kinds}. This "
                    "pattern is consistent with an influx. Verify with a flow check and follow "
                    "the approved well-control procedure.",
                    a.start_row,
                    a.end_row,
                    a.start_depth,
                )
            )
    if not alerts:
        for a in primary:
            alerts.append(
                Alert(
                    "monitor",
                    f"{a.title} without a confirming second indicator. Monitor and verify.",
                    a.start_row,
                    a.end_row,
                    a.start_depth,
                )
            )
    for u in (e for e in events if e.kind == "underbalance"):
        influx = [p for p in primary if p.start_row <= u.end_row and u.start_row <= p.end_row]
        if not influx:
            alerts.append(
                Alert(
                    "monitor",
                    "Formation pressure exceeds wellbore pressure but no "
                    "flow or pit indicators appear. This is physically "
                    "inconsistent unless the formation is very tight; check the "
                    "data source and pressure values.",
                    u.start_row,
                    u.end_row,
                    u.start_depth,
                )
            )
    for b in (e for e in events if e.kind == "drilling_break"):
        alerts.append(
            Alert(
                "monitor",
                "Drilling break: monitor returns closely; a flow check "
                "is common practice after a drilling break.",
                b.start_row,
                b.end_row,
                b.start_depth,
            )
        )
    return sorted(alerts, key=lambda al: (al.level != "attention", al.start_row))


def analyse(
    frame: pd.DataFrame, matches: list[ColumnMatch], thresholds: Thresholds | None = None
) -> DrillingAnalysis:
    t = thresholds or Thresholds()
    data, units, sources, notes = prepare(frame, matches)
    caps = capabilities(data)
    data = add_derived(data, caps)
    measured = [c for c in data.columns if c not in ("measured_depth", "bit_depth", "bit_tvd")]
    active = data[measured].notna().any(axis=1) if measured else data.notna().any(axis=1)
    if not active.all():
        notes.append(
            f"{int((~active).sum())} rows have no drilling measurements (for example "
            "rows written only by downhole LWD tools); indicators use the "
            f"{int(active.sum())} rows that do."
        )
    events = detect_indicators(data.loc[active], caps, t)
    if "flow_excess_pct" in data:
        units["flow_excess_pct"] = "% of flow in"
    for col, unit in (
        ("overbalance_psi", "psi"),
        ("hydrostatic_psi", "psi"),
        ("mse_psi", "psi"),
        ("d_exponent", "dimensionless"),
        ("ecd_ppg", "ppg"),
    ):
        if col in data:
            units[col] = unit
    return DrillingAnalysis(data, units, sources, caps, events, build_alerts(events), t, notes)


COMPUTED_COLUMNS = (
    "flow_excess_pct",
    "overbalance_psi",
    "hydrostatic_psi",
    "ecd_ppg",
    "mse_psi",
    "d_exponent",
)


def correlation_table(analysis: DrillingAnalysis) -> pd.DataFrame:
    """Spearman rank correlation between measured, varying, non-duplicate parameters.

    Excludes start-up/duplicate rows, PETROAI-computed columns (they correlate with their
    inputs by construction) and exact copies of another column.
    """
    data = analysis.data.drop(index=analysis.excluded_rows, errors="ignore")
    cols = [c for c in data.columns if c not in COMPUTED_COLUMNS and data[c].nunique() > 1]
    kept: list[str] = []
    for c in cols:
        if not any(data[c].equals(data[k]) for k in kept):
            kept.append(c)
    return data[kept].corr(method="spearman")
