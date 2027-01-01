"""Formation pressure equations (US field units).

References
- Bourgoyne et al., *Applied Drilling Engineering* (1986), Ch. 6: pore pressure, gradients.
- Eaton, B.A. "The equation for geopressure prediction from well logs", SPE 5544 (1975).
"""

from __future__ import annotations

from petroai.engineering.results import (
    CalculationError,
    CalculationResult,
    Quantity,
    require_positive,
)

NORMAL_GRADIENT_PSI_FT = 0.465  # typical normal (hydrostatic) pore pressure gradient, saline water
PSI_FT_PER_PPG = 0.052

EATON_EXPONENTS = {"resistivity": 1.2, "sonic": 3.0, "dc_exponent": 1.2}


def pressure_gradient(pressure_psi: float, tvd_ft: float) -> CalculationResult:
    """Gradient = P / TVD (psi/ft); equivalent mud weight = P / (0.052 TVD) (ppg)."""
    require_positive(tvd_ft=tvd_ft)
    if pressure_psi < 0:
        raise CalculationError("pressure_psi cannot be negative.")
    grad = pressure_psi / tvd_ft
    emw = grad / PSI_FT_PER_PPG
    return CalculationResult(
        name="Pressure gradient",
        equation_latex=r"G = \frac{P}{D_{TVD}}, \qquad EMW = \frac{P}{0.052\,D_{TVD}}",
        inputs={
            "P": Quantity(pressure_psi, "psi", "Pressure"),
            "D_TVD": Quantity(tvd_ft, "ft", "True vertical depth"),
        },
        value=grad,
        unit="psi/ft",
        steps=(
            f"G = {pressure_psi:,.1f} / {tvd_ft:,.1f} = {grad:.4f} psi/ft",
            f"EMW = {grad:.4f} / 0.052 = {emw:.3f} ppg",
        ),
        reference="Applied Drilling Engineering (Bourgoyne et al., 1986), Ch. 6",
        extra={"emw": Quantity(emw, "ppg", "Equivalent mud weight")},
    )


def eaton_pore_pressure(
    overburden_gradient: float,
    normal_gradient: float,
    observed: float,
    normal_trend: float,
    method: str = "resistivity",
) -> CalculationResult:
    """Eaton (1975) pore pressure gradient from a log deviation from its normal trend.

    resistivity / dc_exponent:  Pp = S - (S - Pn) (observed / normal)^n
    sonic (transit time):       Pp = S - (S - Pn) (normal / observed)^n
    Gradients in any consistent unit (psi/ft or ppg).
    """
    if method not in EATON_EXPONENTS:
        raise CalculationError(f"Unknown Eaton method '{method}'.")
    require_positive(
        overburden_gradient=overburden_gradient,
        normal_gradient=normal_gradient,
        observed=observed,
        normal_trend=normal_trend,
    )
    if normal_gradient >= overburden_gradient:
        raise CalculationError("Normal gradient must be below the overburden gradient.")
    n = EATON_EXPONENTS[method]
    ratio = normal_trend / observed if method == "sonic" else observed / normal_trend
    pp = overburden_gradient - (overburden_gradient - normal_gradient) * ratio**n
    ratio_text = "normal / observed" if method == "sonic" else "observed / normal"
    return CalculationResult(
        name=f"Eaton pore pressure ({method.replace('_', ' ')})",
        equation_latex=rf"P_p = S - (S - P_n)\left(\text{{{ratio_text}}}\right)^{{{n}}}",
        inputs={
            "S": Quantity(overburden_gradient, "gradient", "Overburden gradient"),
            "P_n": Quantity(normal_gradient, "gradient", "Normal pore pressure gradient"),
            "observed": Quantity(observed, "log unit", "Observed log value"),
            "normal": Quantity(normal_trend, "log unit", "Normal compaction trend value"),
        },
        value=pp,
        unit="same as S",
        steps=(
            f"ratio ({ratio_text}) = {ratio:.4f}",
            f"ratio^{n} = {ratio**n:.4f}",
            f"P_p = {overburden_gradient} - ({overburden_gradient} - {normal_gradient}) x "
            f"{ratio**n:.4f} = {pp:.4f}",
        ),
        assumptions=(
            "Shale-only data points",
            "Normal compaction trend correctly picked",
            "Exponent is a regional default; calibrate against measured pressures",
        ),
        reference="Eaton (1975), SPE 5544",
    )
