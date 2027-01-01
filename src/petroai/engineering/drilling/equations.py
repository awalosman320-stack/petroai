"""Validated drilling equations (US field units).

References
- Bourgoyne, Millheim, Chenevert and Young, *Applied Drilling Engineering*, SPE Textbook
  Series Vol. 2 (1986): hydrostatic pressure (Ch. 4), d-exponent (Ch. 6).
- Teale, R. "The concept of specific energy in rock drilling", Int. J. Rock Mech. Min. Sci.
  2 (1965): mechanical specific energy.
- Jorden, J.R. and Shirley, O.J. "Application of drilling performance data to overpressure
  detection", JPT (1966): d-exponent.
- Rehm, B. and McClendon, R. "Measurement of formation pressure from drilling data",
  SPE 3601 (1971): corrected d-exponent.
"""

from __future__ import annotations

import math

import numpy as np
import numpy.typing as npt

from petroai.engineering.results import (
    CalculationError,
    CalculationResult,
    Quantity,
    require_non_negative,
    require_positive,
)

HYDROSTATIC_CONSTANT = 0.052  # psi/ft per ppg
BAD = "Applied Drilling Engineering (Bourgoyne et al., 1986)"


def hydrostatic_pressure(mud_weight_ppg: float, tvd_ft: float) -> CalculationResult:
    """P = 0.052 x MW x TVD."""
    require_positive(mud_weight_ppg=mud_weight_ppg)
    require_non_negative(tvd_ft=tvd_ft)
    p = HYDROSTATIC_CONSTANT * mud_weight_ppg * tvd_ft
    return CalculationResult(
        name="Hydrostatic pressure",
        equation_latex=r"P_h = 0.052 \, \rho_m \, D_{TVD}",
        inputs={
            "rho_m": Quantity(mud_weight_ppg, "ppg", "Mud weight"),
            "D_TVD": Quantity(tvd_ft, "ft", "True vertical depth"),
        },
        value=p,
        unit="psi",
        steps=(f"P_h = 0.052 x {mud_weight_ppg:.3f} x {tvd_ft:,.1f}", f"P_h = {p:,.1f} psi"),
        assumptions=("Static, incompressible mud column", "Uniform mud density"),
        reference=f"{BAD}, Ch. 4",
    )


def equivalent_circulating_density(
    mud_weight_ppg: float, annular_pressure_loss_psi: float, tvd_ft: float
) -> CalculationResult:
    """ECD = MW + dP_annulus / (0.052 x TVD)."""
    require_positive(mud_weight_ppg=mud_weight_ppg, tvd_ft=tvd_ft)
    require_non_negative(annular_pressure_loss_psi=annular_pressure_loss_psi)
    add = annular_pressure_loss_psi / (HYDROSTATIC_CONSTANT * tvd_ft)
    ecd = mud_weight_ppg + add
    return CalculationResult(
        name="Equivalent circulating density",
        equation_latex=r"ECD = \rho_m + \frac{\Delta P_{ann}}{0.052 \, D_{TVD}}",
        inputs={
            "rho_m": Quantity(mud_weight_ppg, "ppg", "Mud weight"),
            "dP_ann": Quantity(annular_pressure_loss_psi, "psi", "Annular pressure loss"),
            "D_TVD": Quantity(tvd_ft, "ft", "True vertical depth"),
        },
        value=ecd,
        unit="ppg",
        steps=(
            f"{annular_pressure_loss_psi:,.1f} / (0.052 x {tvd_ft:,.1f}) = {add:.4f} ppg",
            f"ECD = {mud_weight_ppg:.3f} + {add:.4f} = {ecd:.4f} ppg",
        ),
        assumptions=("Annular pressure loss measured or modelled separately",),
        reference=f"{BAD}, Ch. 4",
    )


def mechanical_specific_energy(
    wob_lbf: float, bit_diameter_in: float, torque_ftlbf: float, rpm: float, rop_ft_hr: float
) -> CalculationResult:
    """Teale MSE = 4 WOB / (pi d^2) + 480 T N / (d^2 ROP)."""
    require_positive(bit_diameter_in=bit_diameter_in, rop_ft_hr=rop_ft_hr)
    require_non_negative(wob_lbf=wob_lbf, torque_ftlbf=torque_ftlbf, rpm=rpm)
    d2 = bit_diameter_in**2
    axial = 4 * wob_lbf / (math.pi * d2)
    rotary = 480 * torque_ftlbf * rpm / (d2 * rop_ft_hr)
    mse = axial + rotary
    return CalculationResult(
        name="Mechanical specific energy",
        equation_latex=r"MSE = \frac{4\,WOB}{\pi d_b^2} + \frac{480\,T\,N}{d_b^2\,ROP}",
        inputs={
            "WOB": Quantity(wob_lbf, "lbf", "Weight on bit"),
            "d_b": Quantity(bit_diameter_in, "in", "Bit diameter"),
            "T": Quantity(torque_ftlbf, "ft*lbf", "Torque"),
            "N": Quantity(rpm, "rpm", "Rotary speed"),
            "ROP": Quantity(rop_ft_hr, "ft/hr", "Rate of penetration"),
        },
        value=mse,
        unit="psi",
        steps=(
            f"Axial term = 4 x {wob_lbf:,.0f} / (pi x {d2:.3f}) = {axial:,.1f} psi",
            f"Rotary term = 480 x {torque_ftlbf:,.0f} x {rpm:.0f} / ({d2:.3f} x "
            f"{rop_ft_hr:.2f}) = {rotary:,.1f} psi",
            f"MSE = {mse:,.1f} psi",
        ),
        assumptions=(
            "Surface torque and WOB used; downhole values may differ",
            "Efficiency not applied (efficiency-adjusted MSE is lower)",
        ),
        reference="Teale (1965)",
        extra={
            "axial": Quantity(axial, "psi", "Axial term"),
            "rotary": Quantity(rotary, "psi", "Rotary term"),
        },
    )


def d_exponent(
    rop_ft_hr: float, rpm: float, wob_lbf: float, bit_diameter_in: float
) -> CalculationResult:
    """Jorden & Shirley: d = log10(R / 60N) / log10(12 W / (10^6 D))."""
    require_positive(rop_ft_hr=rop_ft_hr, rpm=rpm, wob_lbf=wob_lbf, bit_diameter_in=bit_diameter_in)
    num_arg = rop_ft_hr / (60 * rpm)
    den_arg = 12 * wob_lbf / (1e6 * bit_diameter_in)
    if num_arg >= 1 or den_arg >= 1:
        raise CalculationError("d-exponent is undefined: log arguments must be below 1.")
    d = math.log10(num_arg) / math.log10(den_arg)
    return CalculationResult(
        name="d-exponent",
        equation_latex=r"d = \frac{\log_{10}\left(\frac{R}{60N}\right)}"
        r"{\log_{10}\left(\frac{12W}{10^6 D}\right)}",
        inputs={
            "R": Quantity(rop_ft_hr, "ft/hr", "Rate of penetration"),
            "N": Quantity(rpm, "rpm", "Rotary speed"),
            "W": Quantity(wob_lbf, "lbf", "Weight on bit"),
            "D": Quantity(bit_diameter_in, "in", "Bit diameter"),
        },
        value=d,
        unit="dimensionless",
        steps=(
            f"log10({rop_ft_hr:.3f} / (60 x {rpm:.1f})) = {math.log10(num_arg):.5f}",
            f"log10(12 x {wob_lbf:,.0f} / (1e6 x {bit_diameter_in:.3f})) = "
            f"{math.log10(den_arg):.5f}",
            f"d = {d:.4f}",
        ),
        assumptions=("Same bit type and hydraulics across compared intervals",),
        reference="Jorden and Shirley (1966); " + BAD + ", Ch. 6",
    )


def corrected_d_exponent(d: float, normal_gradient_ppg: float, ecd_ppg: float) -> CalculationResult:
    """Rehm & McClendon: dc = d x (normal pore pressure gradient / ECD)."""
    require_positive(d=d, normal_gradient_ppg=normal_gradient_ppg, ecd_ppg=ecd_ppg)
    dc = d * normal_gradient_ppg / ecd_ppg
    return CalculationResult(
        name="Corrected d-exponent",
        equation_latex=r"d_c = d \, \frac{\rho_{n}}{ECD}",
        inputs={
            "d": Quantity(d, "dimensionless", "d-exponent"),
            "rho_n": Quantity(normal_gradient_ppg, "ppg", "Normal pore pressure gradient"),
            "ECD": Quantity(ecd_ppg, "ppg", "Equivalent circulating density"),
        },
        value=dc,
        unit="dimensionless",
        steps=(f"d_c = {d:.4f} x {normal_gradient_ppg:.3f} / {ecd_ppg:.3f} = {dc:.4f}",),
        assumptions=(
            "A decreasing dc trend in shale suggests rising pore pressure; "
            "it is an indicator, not a measurement",
        ),
        reference="Rehm and McClendon (1971)",
    )


# --- Vectorised versions for whole logs ----------------------------------------------


def hydrostatic_series(mud_weight_ppg: npt.ArrayLike, tvd_ft: npt.ArrayLike) -> np.ndarray:
    result: np.ndarray = (
        HYDROSTATIC_CONSTANT * np.asarray(mud_weight_ppg, float) * np.asarray(tvd_ft, float)
    )
    return result


def mse_series(
    wob: npt.ArrayLike,
    bit_in: npt.ArrayLike,
    torque: npt.ArrayLike,
    rpm: npt.ArrayLike,
    rop: npt.ArrayLike,
) -> np.ndarray:
    d2 = np.asarray(bit_in, float) ** 2
    rop_arr = np.asarray(rop, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = 4 * np.asarray(wob, float) / (np.pi * d2) + 480 * np.asarray(
            torque, float
        ) * np.asarray(rpm, float) / (d2 * rop_arr)
    result: np.ndarray = np.where((rop_arr > 0) & (d2 > 0), out, np.nan)
    return result


def d_exponent_series(
    rop: npt.ArrayLike, rpm: npt.ArrayLike, wob: npt.ArrayLike, bit_in: npt.ArrayLike
) -> np.ndarray:
    r, n, w, b = (np.asarray(x, float) for x in (rop, rpm, wob, bit_in))
    with np.errstate(divide="ignore", invalid="ignore"):
        num = r / (60 * n)
        den = 12 * w / (1e6 * b)
        out = np.log10(num) / np.log10(den)
    valid = (r > 0) & (n > 0) & (w > 0) & (b > 0) & (num < 1) & (den < 1)
    result: np.ndarray = np.where(valid, out, np.nan)
    return result
