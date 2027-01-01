"""Darcy flow, radial inflow, productivity and the radial diffusivity solution.

Field units: k md, h ft, p psi, q STB/d (or bbl/d), mu cP, B rb/STB, r ft, t hours,
ct 1/psi.

References
- Ahmed, T. *Reservoir Engineering Handbook*, 5th ed. (2019), Ch. 6 (fluid flow).
- Lee, J. *Well Testing*, SPE Textbook Series Vol. 1 (1982), Ch. 1.
- Craft and Hawkins (2015), Ch. 7-8.
"""

from __future__ import annotations

import math

import numpy as np
import numpy.typing as npt
from scipy.special import expi

from petroai.engineering.results import (
    CalculationError,
    CalculationResult,
    Quantity,
    require_non_negative,
    require_positive,
)

DARCY_LINEAR = 0.001127  # bbl/d = 0.001127 k A dP / (mu L)
DARCY_RADIAL = 0.00708  # STB/d = 0.00708 k h dP / (mu B ln(re/rw))
LINE_SOURCE = 70.6
DIFFUSIVITY = 948.0
SKIN = 141.2
AHMED = "Ahmed, Reservoir Engineering Handbook (2019), Ch. 6"


def darcy_linear(
    k_md: float,
    area_ft2: float,
    dp_psi: float,
    mu_cp: float,
    length_ft: float,
    b_rb_stb: float = 1.0,
) -> CalculationResult:
    require_positive(
        k_md=k_md, area_ft2=area_ft2, mu_cp=mu_cp, length_ft=length_ft, b_rb_stb=b_rb_stb
    )
    require_non_negative(dp_psi=dp_psi)
    q = DARCY_LINEAR * k_md * area_ft2 * dp_psi / (mu_cp * b_rb_stb * length_ft)
    return CalculationResult(
        name="Linear flow rate (Darcy)",
        equation_latex=r"q = \frac{0.001127\,k\,A\,\Delta p}{\mu\,B\,L}",
        inputs={
            "k": Quantity(k_md, "md", "Permeability"),
            "A": Quantity(area_ft2, "ft2", "Flow area"),
            "dp": Quantity(dp_psi, "psi", "Pressure drop"),
            "mu": Quantity(mu_cp, "cP", "Viscosity"),
            "L": Quantity(length_ft, "ft", "Length"),
            "B": Quantity(b_rb_stb, "rb/STB", "Formation volume factor"),
        },
        value=q,
        unit="STB/d",
        steps=(
            f"q = 0.001127 x {k_md:g} x {area_ft2:g} x {dp_psi:g} / ({mu_cp:g} x "
            f"{b_rb_stb:g} x {length_ft:g})",
            f"q = {q:,.2f} STB/d",
        ),
        assumptions=("Steady-state, single-phase, incompressible, horizontal flow",),
        reference=AHMED,
    )


def radial_steady_state(
    k_md: float,
    h_ft: float,
    pe_psi: float,
    pwf_psi: float,
    mu_cp: float,
    b_rb_stb: float,
    re_ft: float,
    rw_ft: float,
    skin: float = 0.0,
) -> CalculationResult:
    require_positive(k_md=k_md, h_ft=h_ft, mu_cp=mu_cp, b_rb_stb=b_rb_stb, re_ft=re_ft, rw_ft=rw_ft)
    if re_ft <= rw_ft:
        raise CalculationError("Drainage radius must exceed the wellbore radius.")
    if pwf_psi > pe_psi:
        raise CalculationError("pwf above pe means injection, not production.")
    denom = math.log(re_ft / rw_ft) + skin
    if denom <= 0:
        raise CalculationError("ln(re/rw) + S must be positive.")
    q = DARCY_RADIAL * k_md * h_ft * (pe_psi - pwf_psi) / (mu_cp * b_rb_stb * denom)
    return CalculationResult(
        name="Radial flow rate (steady state)",
        equation_latex=r"q = \frac{0.00708\,k\,h\,(p_e - p_{wf})}"
        r"{\mu\,B\,\left[\ln(r_e/r_w) + S\right]}",
        inputs={
            "k": Quantity(k_md, "md", "Permeability"),
            "h": Quantity(h_ft, "ft", "Net pay"),
            "p_e": Quantity(pe_psi, "psi", "Pressure at drainage boundary"),
            "p_wf": Quantity(pwf_psi, "psi", "Flowing bottomhole pressure"),
            "mu": Quantity(mu_cp, "cP", "Oil viscosity"),
            "B": Quantity(b_rb_stb, "rb/STB", "Oil FVF"),
            "r_e": Quantity(re_ft, "ft", "Drainage radius"),
            "r_w": Quantity(rw_ft, "ft", "Wellbore radius"),
            "S": Quantity(skin, "-", "Skin factor"),
        },
        value=q,
        unit="STB/d",
        steps=(
            f"ln(re/rw) = ln({re_ft:g}/{rw_ft:g}) = {math.log(re_ft / rw_ft):.4f}",
            f"Denominator = {mu_cp:g} x {b_rb_stb:g} x ({math.log(re_ft / rw_ft):.4f} + "
            f"{skin:g}) = {mu_cp * b_rb_stb * denom:.4f}",
            f"q = 0.00708 x {k_md:g} x {h_ft:g} x {pe_psi - pwf_psi:g} / "
            f"{mu_cp * b_rb_stb * denom:.4f} = {q:,.1f} STB/d",
        ),
        assumptions=(
            "Steady state (constant pressure at re)",
            "Single-phase oil above bubble point",
            "Homogeneous, isotropic, fully penetrating well",
        ),
        reference=AHMED,
    )


def radial_pseudo_steady_state(
    k_md: float,
    h_ft: float,
    p_avg_psi: float,
    pwf_psi: float,
    mu_cp: float,
    b_rb_stb: float,
    re_ft: float,
    rw_ft: float,
    skin: float = 0.0,
) -> CalculationResult:
    """Bounded circular drainage area.

    q = 0.00708 k h (p_avg - pwf) / (mu B (ln(re/rw) - 0.75 + S))
    """
    require_positive(k_md=k_md, h_ft=h_ft, mu_cp=mu_cp, b_rb_stb=b_rb_stb, re_ft=re_ft, rw_ft=rw_ft)
    if re_ft <= rw_ft or pwf_psi > p_avg_psi:
        raise CalculationError("Need re > rw and pwf <= average reservoir pressure.")
    denom = math.log(re_ft / rw_ft) - 0.75 + skin
    if denom <= 0:
        raise CalculationError("ln(re/rw) - 0.75 + S must be positive.")
    q = DARCY_RADIAL * k_md * h_ft * (p_avg_psi - pwf_psi) / (mu_cp * b_rb_stb * denom)
    j = q / (p_avg_psi - pwf_psi) if p_avg_psi > pwf_psi else float("nan")
    return CalculationResult(
        name="Radial flow rate (pseudo-steady state)",
        equation_latex=r"q = \frac{0.00708\,k\,h\,(\bar{p} - p_{wf})}"
        r"{\mu\,B\,\left[\ln(r_e/r_w) - 0.75 + S\right]}",
        inputs={
            "k": Quantity(k_md, "md", "Permeability"),
            "h": Quantity(h_ft, "ft", "Net pay"),
            "p_avg": Quantity(p_avg_psi, "psi", "Average reservoir pressure"),
            "p_wf": Quantity(pwf_psi, "psi", "Flowing bottomhole pressure"),
            "mu": Quantity(mu_cp, "cP", "Oil viscosity"),
            "B": Quantity(b_rb_stb, "rb/STB", "Oil FVF"),
            "r_e": Quantity(re_ft, "ft", "Drainage radius"),
            "r_w": Quantity(rw_ft, "ft", "Wellbore radius"),
            "S": Quantity(skin, "-", "Skin factor"),
        },
        value=q,
        unit="STB/d",
        steps=(
            f"ln(re/rw) - 0.75 + S = {math.log(re_ft / rw_ft):.4f} - 0.75 + {skin:g} = {denom:.4f}",
            f"q = 0.00708 x {k_md:g} x {h_ft:g} x {p_avg_psi - pwf_psi:g} / ({mu_cp:g} x "
            f"{b_rb_stb:g} x {denom:.4f}) = {q:,.1f} STB/d",
            f"Productivity index J = q / (p_avg - pwf) = {j:.4f} STB/d/psi",
        ),
        assumptions=(
            "Pseudo-steady state: boundaries felt, pressure declining uniformly",
            "Circular drainage area, well at centre",
            "Single-phase oil",
        ),
        reference=AHMED,
        extra={"J": Quantity(j, "STB/d/psi", "Productivity index")},
    )


def productivity_index(rate_stb_d: float, p_avg_psi: float, pwf_psi: float) -> CalculationResult:
    require_positive(rate_stb_d=rate_stb_d)
    if p_avg_psi <= pwf_psi:
        raise CalculationError("Average reservoir pressure must exceed pwf.")
    j = rate_stb_d / (p_avg_psi - pwf_psi)
    aof = j * p_avg_psi
    return CalculationResult(
        name="Productivity index",
        equation_latex=r"J = \frac{q_o}{\bar{p} - p_{wf}}",
        inputs={
            "q_o": Quantity(rate_stb_d, "STB/d", "Oil rate"),
            "p_avg": Quantity(p_avg_psi, "psi", "Average reservoir pressure"),
            "p_wf": Quantity(pwf_psi, "psi", "Flowing bottomhole pressure"),
        },
        value=j,
        unit="STB/d/psi",
        steps=(
            f"J = {rate_stb_d:g} / ({p_avg_psi:g} - {pwf_psi:g}) = {j:.4f} STB/d/psi",
            f"Straight-line AOF = J x p_avg = {aof:,.0f} STB/d",
        ),
        assumptions=("Straight-line IPR: valid above the bubble point only",),
        reference=AHMED,
        extra={"aof": Quantity(aof, "STB/d", "Absolute open flow (straight line)")},
    )


def skin_pressure_drop(
    rate_stb_d: float, mu_cp: float, b_rb_stb: float, k_md: float, h_ft: float, skin: float
) -> CalculationResult:
    require_positive(mu_cp=mu_cp, b_rb_stb=b_rb_stb, k_md=k_md, h_ft=h_ft)
    dps = SKIN * rate_stb_d * mu_cp * b_rb_stb * skin / (k_md * h_ft)
    return CalculationResult(
        name="Pressure drop due to skin",
        equation_latex=r"\Delta p_{skin} = \frac{141.2\,q\,\mu\,B}{k\,h}\,S",
        inputs={
            "q": Quantity(rate_stb_d, "STB/d", "Rate"),
            "mu": Quantity(mu_cp, "cP", "Viscosity"),
            "B": Quantity(b_rb_stb, "rb/STB", "FVF"),
            "k": Quantity(k_md, "md", "Permeability"),
            "h": Quantity(h_ft, "ft", "Net pay"),
            "S": Quantity(skin, "-", "Skin factor"),
        },
        value=dps,
        unit="psi",
        steps=(
            f"dp_skin = 141.2 x {rate_stb_d:g} x {mu_cp:g} x {b_rb_stb:g} x {skin:g} / "
            f"({k_md:g} x {h_ft:g}) = {dps:,.1f} psi",
        ),
        assumptions=("Positive skin = damage, negative = stimulation",),
        reference="Hawkins (1956); " + AHMED,
    )


# --- Radial diffusivity: line-source (exponential integral) solution --------------------


def _ei_argument(
    phi: float, mu: float, ct: float, r: npt.ArrayLike, k: float, t: npt.ArrayLike
) -> np.ndarray:
    result: np.ndarray = (
        DIFFUSIVITY * phi * mu * ct * np.asarray(r, float) ** 2 / (k * np.asarray(t, float))
    )
    return result


def line_source_pressure(
    pi_psi: float,
    q_stb_d: float,
    b_rb_stb: float,
    mu_cp: float,
    k_md: float,
    h_ft: float,
    phi: float,
    ct_per_psi: float,
    r_ft: npt.ArrayLike,
    t_hr: npt.ArrayLike,
) -> np.ndarray:
    """p(r,t) = pi + 70.6 q mu B / (k h) * Ei(-948 phi mu ct r^2 / (k t)).  Vectorised."""
    x = _ei_argument(phi, mu_cp, ct_per_psi, r_ft, k_md, t_hr)
    result: np.ndarray = pi_psi + LINE_SOURCE * q_stb_d * mu_cp * b_rb_stb / (k_md * h_ft) * expi(
        -x
    )
    return result


def line_source(
    pi_psi: float,
    q_stb_d: float,
    b_rb_stb: float,
    mu_cp: float,
    k_md: float,
    h_ft: float,
    phi: float,
    ct_per_psi: float,
    r_ft: float,
    t_hr: float,
    rw_ft: float,
    re_ft: float | None = None,
) -> CalculationResult:
    require_positive(
        q_stb_d=q_stb_d,
        b_rb_stb=b_rb_stb,
        mu_cp=mu_cp,
        k_md=k_md,
        h_ft=h_ft,
        ct_per_psi=ct_per_psi,
        r_ft=r_ft,
        t_hr=t_hr,
        rw_ft=rw_ft,
    )
    if not 0 < phi < 1:
        raise CalculationError("Porosity must be a fraction between 0 and 1.")
    x = float(_ei_argument(phi, mu_cp, ct_per_psi, r_ft, k_md, t_hr))
    ei = float(expi(-x))
    coef = LINE_SOURCE * q_stb_d * mu_cp * b_rb_stb / (k_md * h_ft)
    p = pi_psi + coef * ei
    notes = [
        "Infinite-acting, homogeneous reservoir; constant rate; slightly compressible "
        "single-phase fluid",
        "Skin not included in Ei solution",
    ]
    t_min = 3.79e5 * phi * mu_cp * ct_per_psi * rw_ft**2 / k_md
    if t_hr < t_min:
        notes.append(f"t is below the validity limit {t_min:.2e} hr (wellbore-storage era)")
    if re_ft is not None:
        t_max = DIFFUSIVITY * phi * mu_cp * ct_per_psi * re_ft**2 / k_md
        if t_hr > t_max:
            notes.append(
                f"t exceeds {t_max:,.1f} hr: boundary effects, reservoir no longer "
                "infinite-acting - result not valid"
            )
    log_approx = (
        "" if x >= 0.01 else f" (x < 0.01, so Ei(-x) ~ ln(1.781 x) = {math.log(1.781 * x):.4f})"
    )
    return CalculationResult(
        name="Pressure at radius r and time t (line source)",
        equation_latex=r"p(r,t) = p_i + \frac{70.6\,q\,\mu\,B}{k\,h}\,"
        r"\mathrm{Ei}\!\left(-\frac{948\,\phi\,\mu\,c_t\,r^2}{k\,t}\right)",
        inputs={
            "p_i": Quantity(pi_psi, "psi", "Initial pressure"),
            "q": Quantity(q_stb_d, "STB/d", "Rate"),
            "B": Quantity(b_rb_stb, "rb/STB", "FVF"),
            "mu": Quantity(mu_cp, "cP", "Viscosity"),
            "k": Quantity(k_md, "md", "Permeability"),
            "h": Quantity(h_ft, "ft", "Net pay"),
            "phi": Quantity(phi, "fraction", "Porosity"),
            "c_t": Quantity(ct_per_psi, "1/psi", "Total compressibility"),
            "r": Quantity(r_ft, "ft", "Radius"),
            "t": Quantity(t_hr, "hr", "Time"),
        },
        value=p,
        unit="psi",
        steps=(
            f"x = 948 x {phi} x {mu_cp} x {ct_per_psi:.3e} x {r_ft:g}^2 / ({k_md:g} x "
            f"{t_hr:g}) = {x:.4e}",
            f"Ei(-x) = {ei:.4f}{log_approx}",
            f"70.6 q mu B / (k h) = {coef:.4f} psi",
            f"p = {pi_psi:g} + {coef:.4f} x ({ei:.4f}) = {p:,.1f} psi",
        ),
        assumptions=tuple(notes),
        reference="Lee, Well Testing (1982), Ch. 1; " + AHMED,
        extra={"x": Quantity(x, "-", "Ei argument"), "ei": Quantity(ei, "-", "Ei(-x)")},
    )
