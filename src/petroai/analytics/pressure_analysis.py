"""Pressure-versus-depth analysis and abnormal pressure detection."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from petroai.engineering.pressure.equations import NORMAL_GRADIENT_PSI_FT, PSI_FT_PER_PPG


@dataclass(frozen=True)
class PressureZone:
    classification: str  # "abnormal (over)pressure", "subnormal pressure", "normal"
    start_row: int
    end_row: int
    top_depth: float
    base_depth: float
    mean_gradient_psi_ft: float
    mean_emw_ppg: float
    n_rows: int


@dataclass
class PressureProfile:
    data: pd.DataFrame  # depth, pressures, gradients, emw
    zones: list[PressureZone]
    normal_gradient: float
    margin_psi_ft: float
    depth_column: str
    notes: list[str]


def pressure_profile(
    analysis_data: pd.DataFrame,
    normal_gradient: float = NORMAL_GRADIENT_PSI_FT,
    margin_psi_ft: float = 0.02,
    min_rows: int = 5,
) -> PressureProfile | None:
    """Gradients and pressure regime zones from formation pressure vs TVD (or MD)."""
    if "formation_pressure" not in analysis_data:
        return None
    depth_col = (
        "bit_tvd"
        if "bit_tvd" in analysis_data
        else next((c for c in ("measured_depth", "bit_depth") if c in analysis_data), None)
    )
    if depth_col is None:
        return None
    notes = []
    if depth_col != "bit_tvd":
        notes.append("No TVD column: measured depth used, so gradients assume a vertical well.")
    d = pd.DataFrame(
        {
            "depth": analysis_data[depth_col],
            "formation_pressure": analysis_data["formation_pressure"],
        }
    )
    for extra in ("bottomhole_pressure", "hydrostatic_psi"):
        if extra in analysis_data:
            d[extra] = analysis_data[extra]
    d = d[d["depth"] > 0]
    d["normal_pressure"] = normal_gradient * d["depth"]
    d["fp_gradient"] = d["formation_pressure"] / d["depth"]
    d["fp_emw_ppg"] = d["fp_gradient"] / PSI_FT_PER_PPG

    label = np.where(
        d["fp_gradient"] > normal_gradient + margin_psi_ft,
        "abnormal (over)pressure",
        np.where(
            d["fp_gradient"] < normal_gradient - margin_psi_ft, "subnormal pressure", "normal"
        ),
    )
    zones: list[PressureZone] = []
    start = 0
    for pos in range(1, len(d) + 1):
        if pos == len(d) or label[pos] != label[start]:
            if pos - start >= min_rows:
                seg = d.iloc[start:pos]
                zones.append(
                    PressureZone(
                        str(label[start]),
                        int(seg.index[0]),
                        int(seg.index[-1]),
                        float(seg["depth"].min()),
                        float(seg["depth"].max()),
                        float(seg["fp_gradient"].mean()),
                        float(seg["fp_emw_ppg"].mean()),
                        len(seg),
                    )
                )
            start = pos
    return PressureProfile(d, zones, normal_gradient, margin_psi_ft, depth_col, notes)
