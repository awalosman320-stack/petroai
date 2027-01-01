"""Production data analysis: rates, water cut, GOR, cumulatives and notable events."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from petroai.data.column_mapper import ColumnMatch

SINGLE_WELL = "Well 1"


@dataclass(frozen=True)
class ProductionEvent:
    well: str
    date: pd.Timestamp
    kind: str
    message: str


@dataclass
class ProductionData:
    data: pd.DataFrame  # date, well, oil, gas, water, liquid, water_cut, gor, cum_*
    units: dict[str, str]
    notes: list[str] = field(default_factory=list)

    @property
    def wells(self) -> list[str]:
        return sorted(self.data["well"].unique())


class ProductionDataError(ValueError):
    pass


def prepare(frame: pd.DataFrame, matches: list[ColumnMatch]) -> ProductionData:
    by = {m.canonical: m for m in matches if m.canonical}
    if "date" not in by or "oil_rate" not in by:
        raise ProductionDataError(
            "Production analysis needs at least a date column and an oil rate column."
        )
    notes: list[str] = []
    d = pd.DataFrame({"date": pd.to_datetime(frame[by["date"].original], errors="coerce")})
    bad_dates = int(d["date"].isna().sum())
    if bad_dates:
        notes.append(f"{bad_dates} rows with unreadable dates were left out.")
    d["well"] = frame[by["well"].original].astype(str) if "well" in by else SINGLE_WELL
    units: dict[str, str] = {}
    for canon, col in (("oil_rate", "oil"), ("gas_rate", "gas"), ("water_rate", "water")):
        if canon in by:
            d[col] = pd.to_numeric(frame[by[canon].original], errors="coerce")
            units[col] = by[canon].unit or "unknown"
            if by[canon].unit_source in ("assumed default", "unknown"):
                notes.append(f"{col.title()} rate unit {units[col]} is {by[canon].unit_source}.")
    d = d.dropna(subset=["date"]).sort_values(["well", "date"]).reset_index(drop=True)
    negatives = int((d[[c for c in ("oil", "gas", "water") if c in d]] < 0).sum().sum())
    if negatives:
        notes.append(f"{negatives} negative rate values found; they are kept as recorded.")

    if "water" in d:
        d["liquid"] = d["oil"] + d["water"]
        with np.errstate(divide="ignore", invalid="ignore"):
            d["water_cut"] = np.where(d["liquid"] > 0, d["water"] / d["liquid"], np.nan)
        units["liquid"], units["water_cut"] = units["oil"], "fraction"
    if "gas" in d:
        factor, gor_unit = _gor_factor(units.get("gas", ""), units.get("oil", ""))
        with np.errstate(divide="ignore", invalid="ignore"):
            d["gor"] = np.where(d["oil"] > 0, factor * d["gas"] / d["oil"], np.nan)
        units["gor"] = gor_unit

    # Cumulative volumes: rate x days until the next record (median spacing for the last).
    for well, idx in d.groupby("well").groups.items():
        dates = d.loc[idx, "date"]
        dt = dates.diff().shift(-1).dt.days
        spacing = float(dt.median()) if dt.notna().any() else 1.0
        dt = dt.fillna(spacing)
        for col in ("oil", "gas", "water"):
            if col in d:
                d.loc[idx, f"cum_{col}"] = (d.loc[idx, col].clip(lower=0) * dt).cumsum()
        if well == SINGLE_WELL:
            notes.append("No well column: all rows treated as one well.")
    for col in ("oil", "gas", "water"):
        if col in units:
            units[f"cum_{col}"] = units[col].replace("/d", "")
    return ProductionData(d, units, notes)


def _gor_factor(gas_unit: str, oil_unit: str) -> tuple[float, str]:
    g, o = gas_unit.lower(), oil_unit.lower()
    if g.startswith("mscf") and o.startswith("stb"):
        return 1000.0, "scf/STB"
    if g.startswith("scf") and o.startswith("stb"):
        return 1.0, "scf/STB"
    if g.startswith("sm3") and o.startswith("sm3"):
        return 1.0, "Sm3/Sm3"
    return 1.0, f"{gas_unit or '?'} per {oil_unit or '?'}"


def well_summary(pdata: ProductionData) -> pd.DataFrame:
    rows = []
    for well, g in pdata.data.groupby("well"):
        producing = g[g["oil"] > 0]
        last = producing.iloc[-1] if len(producing) else g.iloc[-1]
        rows.append(
            {
                "Well": well,
                "First date": g["date"].min().date(),
                "Last date": g["date"].max().date(),
                f"Peak oil ({pdata.units['oil']})": round(float(g["oil"].max()), 1),
                f"Latest oil ({pdata.units['oil']})": round(float(last["oil"]), 1),
                f"Cum oil ({pdata.units.get('cum_oil', '')})": round(float(g["cum_oil"].iloc[-1])),
                "Latest water cut": None
                if "water_cut" not in g
                else round(float(last["water_cut"]), 3),
                f"Latest GOR ({pdata.units.get('gor', '')})": None
                if "gor" not in g
                else round(float(last["gor"]), 0),
            }
        )
    return pd.DataFrame(rows)


def detect_events(
    pdata: ProductionData,
    breakthrough_wc: float = 0.02,
    drop_fraction: float = 0.4,
    rise_fraction: float = 0.3,
    gor_rise_ratio: float = 1.5,
) -> list[ProductionEvent]:
    events: list[ProductionEvent] = []
    for well, g in pdata.data.groupby("well"):
        g = g.reset_index(drop=True)
        oil = g["oil"]
        shut = oil <= 0
        for start in g.index[shut & ~shut.shift(1, fill_value=False)]:
            end = start
            while end + 1 < len(g) and shut[end + 1]:
                end += 1
            events.append(
                ProductionEvent(
                    well,
                    g["date"][start],
                    "shut_in",
                    f"No oil production for {end - start + 1} record(s).",
                )
            )
        producing = g[~shut]
        change = producing["oil"].pct_change()
        for i in producing.index[1:]:
            prev_i = producing.index[producing.index.get_loc(i) - 1]
            if i - prev_i > 1:
                continue  # comparison across a shut-in is not meaningful
            if change[i] <= -drop_fraction:
                events.append(
                    ProductionEvent(
                        well,
                        g["date"][i],
                        "rate_drop",
                        f"Oil rate fell {-change[i]:.0%} in one step.",
                    )
                )
            elif change[i] >= rise_fraction:
                events.append(
                    ProductionEvent(
                        well,
                        g["date"][i],
                        "rate_rise",
                        f"Oil rate rose {change[i]:.0%} in one step "
                        "(workover, stimulation or choke change?).",
                    )
                )
        if "water_cut" in g:
            wc = g["water_cut"].fillna(0)
            if wc.iloc[:3].mean() < breakthrough_wc:
                above = wc > breakthrough_wc
                sustained = (
                    above & above.shift(-1, fill_value=False) & above.shift(-2, fill_value=False)
                )
                if sustained.any():
                    i = int(sustained.idxmax())
                    events.append(
                        ProductionEvent(
                            well,
                            g["date"][i],
                            "water_breakthrough",
                            f"Water cut rose above {breakthrough_wc:.0%} and stayed there.",
                        )
                    )
        if "gor" in g:
            gor = g["gor"].dropna()
            if len(gor) >= 12:
                early, late = gor.iloc[:6].median(), gor.iloc[-6:].median()
                if early > 0 and late / early >= gor_rise_ratio:
                    i = int(g.index[(g["gor"] > early * 1.2).fillna(False)].min())
                    events.append(
                        ProductionEvent(
                            well,
                            g["date"][i],
                            "gor_rise",
                            f"GOR rose from about {early:,.0f} to {late:,.0f} "
                            f"{pdata.units.get('gor', '')}: consistent with reservoir pressure "
                            "below the bubble point or gas coning.",
                        )
                    )
    return sorted(events, key=lambda e: (e.well, e.date))


def water_cut_trend(pdata: ProductionData, well: str, months: int = 12) -> float | None:
    """Water cut change per year over the most recent period (fraction/yr)."""
    if "water_cut" not in pdata.data:
        return None
    g = pdata.data[(pdata.data["well"] == well) & pdata.data["water_cut"].notna()]
    g = g[g["date"] >= g["date"].max() - pd.DateOffset(months=months)]
    if len(g) < 3:
        return None
    years = (g["date"] - g["date"].min()).dt.days / 365.25
    return float(np.polyfit(years, g["water_cut"], 1)[0])
