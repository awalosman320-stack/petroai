"""Black-oil PVT correlations (field units: psia, deg F, scf/STB, rb/STB, cP).

References
- Standing, M.B. "A pressure-volume-temperature correlation for mixtures of California
  oils and gases", API Drilling & Production Practice (1947).
- Beggs, H.D. and Robinson, J.R. "Estimating the viscosity of crude oil systems",
  JPT (Sept 1975).
- Ahmed, T. *Reservoir Engineering Handbook*, 5th ed. (2019), Ch. 2.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from petroai.engineering.results import (
    CalculationError,
    CalculationResult,
    Quantity,
    require_positive,
)

# Data ranges of Standing's correlation (Ahmed, Table 2-?); outside them results are less reliable.
STANDING_RANGES = {
    "api": (16.5, 63.8),
    "temperature_f": (100.0, 258.0),
    "gas_gravity": (0.59, 0.95),
    "pressure_psia": (130.0, 7000.0),
}


def oil_specific_gravity(api: float) -> float:
    return 141.5 / (131.5 + api)


def _range_notes(**values: float) -> tuple[str, ...]:
    notes = []
    for name, value in values.items():
        low, high = STANDING_RANGES[name]
        if not low <= value <= high:
            notes.append(
                f"{name} = {value:g} is outside Standing's data range "
                f"({low:g}-{high:g}); treat the result as indicative"
            )
    return tuple(notes)


def _check(api: float, temperature_f: float, gas_gravity: float) -> None:
    require_positive(api=api, temperature_f=temperature_f, gas_gravity=gas_gravity)


def standing_rs(
    pressure_psia: float, api: float, temperature_f: float, gas_gravity: float
) -> float:
    """Solution GOR below or at the bubble point (scf/STB)."""
    x = 0.0125 * api - 0.00091 * temperature_f
    return float(gas_gravity * ((pressure_psia / 18.2 + 1.4) * 10**x) ** 1.2048)


def standing_pb(rs_scf_stb: float, api: float, temperature_f: float, gas_gravity: float) -> float:
    """Bubble-point pressure (psia) for a given solution GOR."""
    a = 0.00091 * temperature_f - 0.0125 * api
    return float(18.2 * ((rs_scf_stb / gas_gravity) ** 0.83 * 10**a - 1.4))


def standing_bo(rs_scf_stb: float, api: float, temperature_f: float, gas_gravity: float) -> float:
    """Oil formation volume factor at or below the bubble point (rb/STB)."""
    gamma_o = oil_specific_gravity(api)
    return float(
        0.9759
        + 0.00012 * (rs_scf_stb * (gas_gravity / gamma_o) ** 0.5 + 1.25 * temperature_f) ** 1.2
    )


def beggs_robinson_dead_oil(api: float, temperature_f: float) -> float:
    x = temperature_f**-1.163 * math.exp(6.9824 - 0.04658 * api)
    return float(10**x - 1)


def beggs_robinson_live_oil(mu_dead: float, rs_scf_stb: float) -> float:
    a = 10.715 * (rs_scf_stb + 100) ** -0.515
    b = 5.44 * (rs_scf_stb + 150) ** -0.338
    return float(a * mu_dead**b)


def bubble_point(
    rs_scf_stb: float, api: float, temperature_f: float, gas_gravity: float
) -> CalculationResult:
    _check(api, temperature_f, gas_gravity)
    require_positive(rs_scf_stb=rs_scf_stb)
    a = 0.00091 * temperature_f - 0.0125 * api
    pb = standing_pb(rs_scf_stb, api, temperature_f, gas_gravity)
    return CalculationResult(
        name="Bubble-point pressure (Standing)",
        equation_latex=r"p_b = 18.2\left[\left(\frac{R_s}{\gamma_g}\right)^{0.83}10^{a} - 1.4"
        r"\right],\quad a = 0.00091\,T - 0.0125\,API",
        inputs={
            "R_s": Quantity(rs_scf_stb, "scf/STB", "Solution GOR at bubble point"),
            "API": Quantity(api, "deg API", "Oil gravity"),
            "T": Quantity(temperature_f, "deg F", "Reservoir temperature"),
            "gamma_g": Quantity(gas_gravity, "air = 1", "Gas specific gravity"),
        },
        value=pb,
        unit="psia",
        steps=(
            f"a = 0.00091 x {temperature_f:g} - 0.0125 x {api:g} = {a:.5f}",
            f"(Rs/gamma_g)^0.83 = ({rs_scf_stb:g}/{gas_gravity:g})^0.83 = "
            f"{(rs_scf_stb / gas_gravity) ** 0.83:.3f}",
            f"pb = 18.2 x ({(rs_scf_stb / gas_gravity) ** 0.83:.3f} x {10**a:.5f} - 1.4) = "
            f"{pb:,.0f} psia",
        ),
        assumptions=(
            "California crude data base; typical accuracy about 5-10 %",
            *_range_notes(api=api, temperature_f=temperature_f, gas_gravity=gas_gravity),
        ),
        reference="Standing (1947); Ahmed (2019), Ch. 2",
    )


@dataclass(frozen=True)
class PvtPoint:
    pressure_psia: float
    rs: float
    bo: float
    mu_o: float
    saturated: bool


def black_oil_table(
    pressures: list[float],
    api: float,
    temperature_f: float,
    gas_gravity: float,
    rsb_scf_stb: float,
    co_per_psi: float = 1.0e-5,
) -> tuple[float, list[PvtPoint]]:
    """Rs, Bo, oil viscosity vs pressure. Above pb: Rs = Rsb, Bo = Bob exp(co (pb - p))."""
    _check(api, temperature_f, gas_gravity)
    require_positive(rsb_scf_stb=rsb_scf_stb)
    pb = standing_pb(rsb_scf_stb, api, temperature_f, gas_gravity)
    bob = standing_bo(rsb_scf_stb, api, temperature_f, gas_gravity)
    mu_dead = beggs_robinson_dead_oil(api, temperature_f)
    mu_ob = beggs_robinson_live_oil(mu_dead, rsb_scf_stb)
    points = []
    for p in pressures:
        if p <= 0:
            raise CalculationError("Pressures must be positive.")
        if p <= pb:
            rs = min(standing_rs(p, api, temperature_f, gas_gravity), rsb_scf_stb)
            points.append(
                PvtPoint(
                    p,
                    rs,
                    standing_bo(rs, api, temperature_f, gas_gravity),
                    beggs_robinson_live_oil(mu_dead, rs),
                    True,
                )
            )
        else:
            bo = bob * math.exp(co_per_psi * (pb - p))
            # Vazquez-Beggs undersaturated viscosity
            m = 2.6 * p**1.187 * math.exp(-11.513 - 8.98e-5 * p)
            points.append(PvtPoint(p, rsb_scf_stb, bo, mu_ob * (p / pb) ** m, False))
    return pb, points


def oil_properties(
    pressure_psia: float, api: float, temperature_f: float, gas_gravity: float, rsb_scf_stb: float
) -> CalculationResult:
    pb, (pt,) = black_oil_table([pressure_psia], api, temperature_f, gas_gravity, rsb_scf_stb)
    state = "saturated (at or below pb)" if pt.saturated else "undersaturated (above pb)"
    return CalculationResult(
        name="Oil PVT properties",
        equation_latex=r"B_o = 0.9759 + 0.00012\left[R_s\left(\frac{\gamma_g}{\gamma_o}"
        r"\right)^{0.5} + 1.25\,T\right]^{1.2}",
        inputs={
            "p": Quantity(pressure_psia, "psia", "Pressure"),
            "API": Quantity(api, "deg API", "Oil gravity"),
            "T": Quantity(temperature_f, "deg F", "Temperature"),
            "gamma_g": Quantity(gas_gravity, "air = 1", "Gas gravity"),
            "R_sb": Quantity(rsb_scf_stb, "scf/STB", "Solution GOR at bubble point"),
        },
        value=pt.bo,
        unit="rb/STB",
        steps=(
            f"Bubble point (Standing) = {pb:,.0f} psia; oil is {state}",
            f"Rs = {pt.rs:,.1f} scf/STB",
            f"Bo = {pt.bo:.4f} rb/STB",
            f"Oil viscosity (Beggs-Robinson{'' if pt.saturated else ', Vazquez-Beggs above pb'})"
            f" = {pt.mu_o:.3f} cP",
        ),
        assumptions=(
            "Above pb: Bo = Bob exp(co (pb - p)) with co = 1e-5 1/psi",
            *_range_notes(api=api, temperature_f=temperature_f, gas_gravity=gas_gravity),
        ),
        reference="Standing (1947); Beggs and Robinson (1975); Vazquez and Beggs (1980)",
        extra={
            "pb": Quantity(pb, "psia", "Bubble point"),
            "rs": Quantity(pt.rs, "scf/STB", "Rs"),
            "mu_o": Quantity(pt.mu_o, "cP", "Oil viscosity"),
        },
    )


def gas_fvf(z: float, temperature_f: float, pressure_psia: float) -> CalculationResult:
    """Bg = 0.02827 z T / p (ft3/scf), T in deg R."""
    require_positive(z=z, pressure_psia=pressure_psia)
    t_r = temperature_f + 459.67
    bg = 0.02827 * z * t_r / pressure_psia
    return CalculationResult(
        name="Gas formation volume factor",
        equation_latex=r"B_g = 0.02827\,\frac{z\,T}{p}",
        inputs={
            "z": Quantity(z, "-", "Gas deviation factor"),
            "T": Quantity(temperature_f, "deg F", "Temperature"),
            "p": Quantity(pressure_psia, "psia", "Pressure"),
        },
        value=bg,
        unit="ft3/scf",
        steps=(
            f"T = {temperature_f:g} + 459.67 = {t_r:.2f} deg R",
            f"Bg = 0.02827 x {z:g} x {t_r:.2f} / {pressure_psia:g} = {bg:.6f} ft3/scf",
            f"= {bg / 5.615:.6f} rb/scf",
        ),
        assumptions=("Standard conditions 14.7 psia and 60 deg F",),
        reference="Ahmed (2019), Ch. 2",
        extra={"bg_rb": Quantity(bg / 5.615, "rb/scf", "Bg in rb/scf")},
    )
