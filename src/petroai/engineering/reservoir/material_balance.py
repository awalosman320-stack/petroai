"""Oil material balance, Havlena-Odeh straight-line form (no aquifer).

F = N (Eo + m Eg + Efw)

F   = Np [Bo + (Rp - Rs) Bg] + Wp Bw                 (rb)
Eo  = (Bo - Boi) + (Rsi - Rs) Bg                      (rb/STB)
Eg  = Boi (Bg / Bgi - 1)                              (rb/STB)
Efw = (1 + m) Boi (cw Swi + cf) / (1 - Swi) (pi - p)  (rb/STB)

Bg in rb/scf. References: Havlena and Odeh, JPT (1963); Ahmed (2019), Ch. 11.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from petroai.engineering.results import CalculationError

REQUIRED = ("pressure", "np", "rp", "bo", "rs", "bg")


@dataclass
class MaterialBalanceResult:
    table: pd.DataFrame  # F, Eo, Eg, Efw, Et per pressure step
    n_stb: float  # slope of F vs Et through the origin
    r2: float
    m: float
    notes: list[str]


def havlena_odeh(
    data: pd.DataFrame,
    boi: float,
    rsi: float,
    bgi: float,
    swi: float = 0.2,
    cw: float = 3e-6,
    cf: float = 4e-6,
    m: float = 0.0,
    bw: float = 1.0,
) -> MaterialBalanceResult:
    """Estimate OOIP from production and PVT history.

    data columns: pressure (psia), np (STB), rp (scf/STB, cumulative producing GOR),
    bo (rb/STB), rs (scf/STB), bg (rb/scf); optional wp (STB). First row = initial state
    may be included with np = 0 (it is skipped in the fit).
    """
    missing = [c for c in REQUIRED if c not in data]
    if missing:
        raise CalculationError(f"Missing columns: {', '.join(missing)}")
    if not 0 <= swi < 1:
        raise CalculationError("Swi must be a fraction.")
    d = data.copy().astype(float)
    pi = d["pressure"].iloc[0] if d["np"].iloc[0] == 0 else d["pressure"].max()
    wp = d["wp"] if "wp" in d else 0.0
    d["F"] = d["np"] * (d["bo"] + (d["rp"] - d["rs"]) * d["bg"]) + wp * bw
    d["Eo"] = (d["bo"] - boi) + (rsi - d["rs"]) * d["bg"]
    d["Eg"] = boi * (d["bg"] / bgi - 1)
    d["Efw"] = (1 + m) * boi * (cw * swi + cf) / (1 - swi) * (pi - d["pressure"])
    d["Et"] = d["Eo"] + m * d["Eg"] + d["Efw"]
    fit = d[(d["np"] > 0) & (d["Et"] > 0)]
    if len(fit) < 2:
        raise CalculationError("Need at least two production steps with positive expansion.")
    x, y = fit["Et"].to_numpy(), fit["F"].to_numpy()
    n = float((x @ y) / (x @ x))  # least squares through the origin
    residual = y - n * x
    r2 = (
        float(1 - (residual @ residual) / ((y - y.mean()) @ (y - y.mean())))
        if len(y) > 1 and np.var(y) > 0
        else float("nan")
    )
    notes = [
        "No aquifer influx assumed (We = 0). Upward curvature of F vs Et suggests "
        "water influx or an underestimated gas cap."
    ]
    if m == 0:
        notes.append("No initial gas cap (m = 0).")
    return MaterialBalanceResult(d, n, r2, m, notes)
