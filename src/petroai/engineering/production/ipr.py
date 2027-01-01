"""Inflow performance relationships.

References
- Vogel, J.V. "Inflow performance relationships for solution-gas drive wells",
  JPT (Jan 1968).
- Brown, K.E. *The Technology of Artificial Lift Methods*, Vol. 4 (1984): composite IPR.
- Ahmed (2019), Ch. 7.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from petroai.engineering.results import CalculationError, CalculationResult, Quantity


def vogel_ratio(pwf: npt.ArrayLike, p_ref: float) -> np.ndarray:
    x = np.asarray(pwf, float) / p_ref
    result: np.ndarray = 1 - 0.2 * x - 0.8 * x**2
    return result


def composite_ipr_rates(pwf: npt.ArrayLike, pr: float, pb: float, j: float) -> np.ndarray:
    """Straight line above pb, Vogel below (pr >= pb). j in STB/d/psi."""
    p = np.asarray(pwf, float)
    qb = j * max(pr - pb, 0.0)
    vogel_max = j * pb / 1.8
    result: np.ndarray = np.where(p >= pb, j * (pr - p), qb + vogel_max * vogel_ratio(p, pb))
    return result


def ipr_from_test(
    pr_psi: float, q_test: float, pwf_test: float, pb_psi: float | None = None
) -> CalculationResult:
    """Vogel IPR (saturated, pr <= pb) or composite IPR (undersaturated, pr > pb)."""
    if pr_psi <= 0 or q_test <= 0:
        raise CalculationError("Reservoir pressure and test rate must be positive.")
    if not 0 <= pwf_test < pr_psi:
        raise CalculationError("Test pwf must be between 0 and reservoir pressure.")
    pb = pr_psi if pb_psi is None or pb_psi >= pr_psi else pb_psi
    if pb >= pr_psi:  # saturated reservoir: pure Vogel
        ratio = float(vogel_ratio(pwf_test, pr_psi))
        qmax = q_test / ratio
        j_eq = qmax * 1.8 / pr_psi
        return CalculationResult(
            name="Maximum oil rate (Vogel IPR)",
            equation_latex=r"\frac{q_o}{q_{o,max}} = 1 - 0.2\frac{p_{wf}}{\bar{p}_r} - "
            r"0.8\left(\frac{p_{wf}}{\bar{p}_r}\right)^2",
            inputs={
                "p_r": Quantity(pr_psi, "psi", "Average reservoir pressure"),
                "q_test": Quantity(q_test, "STB/d", "Test rate"),
                "p_wf": Quantity(pwf_test, "psi", "Test flowing pressure"),
            },
            value=qmax,
            unit="STB/d",
            steps=(
                f"pwf/pr = {pwf_test:g}/{pr_psi:g} = {pwf_test / pr_psi:.4f}",
                f"1 - 0.2 x {pwf_test / pr_psi:.4f} - 0.8 x {pwf_test / pr_psi:.4f}^2 = "
                f"{ratio:.4f}",
                f"q_max = {q_test:g} / {ratio:.4f} = {qmax:,.1f} STB/d",
            ),
            assumptions=(
                "Solution-gas drive, reservoir at or below bubble point",
                "No skin correction (Vogel's original form)",
            ),
            reference="Vogel (1968)",
            extra={
                "J": Quantity(j_eq, "STB/d/psi", "Equivalent PI at low drawdown"),
                "pb": Quantity(pb, "psi", "Bubble point used"),
            },
        )
    # Undersaturated: find J from the test point, then composite curve
    if pwf_test >= pb:
        j = q_test / (pr_psi - pwf_test)
        how = f"Test above pb: J = {q_test:g} / ({pr_psi:g} - {pwf_test:g}) = {j:.4f}"
    else:
        denom = (pr_psi - pb) + pb / 1.8 * float(vogel_ratio(pwf_test, pb))
        j = q_test / denom
        how = (
            f"Test below pb: J = q / [(pr - pb) + pb/1.8 x (1 - 0.2 x pwf/pb - 0.8 x "
            f"(pwf/pb)^2)] = {j:.4f}"
        )
    qb = j * (pr_psi - pb)
    qmax = qb + j * pb / 1.8
    return CalculationResult(
        name="Maximum oil rate (composite IPR)",
        equation_latex=r"q_o = q_b + \frac{J\,p_b}{1.8}\left[1 - 0.2\frac{p_{wf}}{p_b} - "
        r"0.8\left(\frac{p_{wf}}{p_b}\right)^2\right],\quad q_b = J(\bar{p}_r - p_b)",
        inputs={
            "p_r": Quantity(pr_psi, "psi", "Average reservoir pressure"),
            "p_b": Quantity(pb, "psi", "Bubble-point pressure"),
            "q_test": Quantity(q_test, "STB/d", "Test rate"),
            "p_wf": Quantity(pwf_test, "psi", "Test flowing pressure"),
        },
        value=qmax,
        unit="STB/d",
        steps=(
            how + " STB/d/psi",
            f"q_b = {j:.4f} x ({pr_psi:g} - {pb:g}) = {qb:,.1f} STB/d",
            f"q_max = {qb:,.1f} + {j:.4f} x {pb:g} / 1.8 = {qmax:,.1f} STB/d",
        ),
        assumptions=("Straight-line IPR above pb, Vogel below pb",),
        reference="Vogel (1968); Brown (1984)",
        extra={
            "J": Quantity(j, "STB/d/psi", "Productivity index above pb"),
            "qb": Quantity(qb, "STB/d", "Rate at bubble point"),
            "pb": Quantity(pb, "psi", "Bubble point used"),
        },
    )
