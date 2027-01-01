"""Rock properties and volumetrics (field units unless stated).

References
- Ahmed, T. *Reservoir Engineering Handbook*, 5th ed. (2019), Ch. 4 (rock properties).
- Archie, G.E. "The electrical resistivity log as an aid in determining some reservoir
  characteristics", Trans. AIME 146 (1942).
- Craft, B.C. and Hawkins, M.F. *Applied Petroleum Reservoir Engineering*, 3rd ed. (2015).
"""

from __future__ import annotations

from petroai.engineering.results import (
    CalculationError,
    CalculationResult,
    Quantity,
    require_positive,
)

ACRE_FT_TO_BBL = 7758.0  # 1 acre-ft = 7,758 bbl


def _fraction(name: str, value: float, allow_zero: bool = True) -> None:
    low_ok = value >= 0 if allow_zero else value > 0
    if not (low_ok and value < 1):
        raise CalculationError(f"{name} must be a fraction between 0 and 1 (got {value}).")


def porosity_from_volumes(pore_volume: float, bulk_volume: float) -> CalculationResult:
    require_positive(pore_volume=pore_volume, bulk_volume=bulk_volume)
    if pore_volume >= bulk_volume:
        raise CalculationError("Pore volume must be smaller than bulk volume.")
    phi = pore_volume / bulk_volume
    return CalculationResult(
        name="Porosity (from volumes)",
        equation_latex=r"\phi = \frac{V_p}{V_b}",
        inputs={
            "V_p": Quantity(pore_volume, "cm3", "Pore volume"),
            "V_b": Quantity(bulk_volume, "cm3", "Bulk volume"),
        },
        value=phi,
        unit="fraction",
        steps=(f"phi = {pore_volume:g} / {bulk_volume:g} = {phi:.4f} ({phi:.1%})",),
        assumptions=(
            "Volumes in the same unit; effective porosity if V_p is connected pore volume",
        ),
        reference="Ahmed (2019), Ch. 4",
    )


def porosity_density_log(
    bulk_density: float, matrix_density: float = 2.65, fluid_density: float = 1.0
) -> CalculationResult:
    """phi = (rho_ma - rho_b) / (rho_ma - rho_f), densities in g/cm3."""
    require_positive(
        bulk_density=bulk_density, matrix_density=matrix_density, fluid_density=fluid_density
    )
    if not fluid_density < bulk_density <= matrix_density:
        raise CalculationError("Need fluid density < bulk density <= matrix density.")
    phi = (matrix_density - bulk_density) / (matrix_density - fluid_density)
    return CalculationResult(
        name="Porosity (density log)",
        equation_latex=r"\phi = \frac{\rho_{ma} - \rho_b}{\rho_{ma} - \rho_f}",
        inputs={
            "rho_b": Quantity(bulk_density, "g/cm3", "Bulk density (log)"),
            "rho_ma": Quantity(matrix_density, "g/cm3", "Matrix density"),
            "rho_f": Quantity(fluid_density, "g/cm3", "Fluid density"),
        },
        value=phi,
        unit="fraction",
        steps=(
            f"phi = ({matrix_density} - {bulk_density}) / ({matrix_density} - "
            f"{fluid_density}) = {phi:.4f}",
        ),
        assumptions=(
            "Clean formation (no shale correction)",
            "Matrix 2.65 sandstone, 2.71 limestone, 2.87 dolomite g/cm3",
        ),
        reference="Ahmed (2019), Ch. 4",
    )


def core_permeability(
    flow_rate_cc_s: float,
    viscosity_cp: float,
    length_cm: float,
    area_cm2: float,
    pressure_drop_atm: float,
) -> CalculationResult:
    """Darcy's law in Darcy units: k = q mu L / (A dP)."""
    require_positive(
        flow_rate_cc_s=flow_rate_cc_s,
        viscosity_cp=viscosity_cp,
        length_cm=length_cm,
        area_cm2=area_cm2,
        pressure_drop_atm=pressure_drop_atm,
    )
    k_d = flow_rate_cc_s * viscosity_cp * length_cm / (area_cm2 * pressure_drop_atm)
    return CalculationResult(
        name="Absolute permeability (core flood)",
        equation_latex=r"k = \frac{q\,\mu\,L}{A\,\Delta P}",
        inputs={
            "q": Quantity(flow_rate_cc_s, "cm3/s", "Flow rate"),
            "mu": Quantity(viscosity_cp, "cP", "Fluid viscosity"),
            "L": Quantity(length_cm, "cm", "Core length"),
            "A": Quantity(area_cm2, "cm2", "Cross-sectional area"),
            "dP": Quantity(pressure_drop_atm, "atm", "Pressure drop"),
        },
        value=k_d * 1000,
        unit="md",
        steps=(
            f"k = {flow_rate_cc_s} x {viscosity_cp} x {length_cm} / ({area_cm2} x "
            f"{pressure_drop_atm}) = {k_d:.4f} darcy",
            f"k = {k_d * 1000:,.1f} md",
        ),
        assumptions=(
            "Single-phase, incompressible, laminar flow",
            "Core 100% saturated with the flowing fluid",
            "No Klinkenberg (gas slippage) correction",
        ),
        reference="Darcy (1856); Ahmed (2019), Ch. 4",
    )


def archie_water_saturation(
    rt: float, rw: float, porosity: float, a: float = 1.0, m: float = 2.0, n: float = 2.0
) -> CalculationResult:
    """Sw = ((a Rw) / (phi^m Rt))^(1/n)."""
    require_positive(rt=rt, rw=rw, a=a, m=m, n=n)
    _fraction("porosity", porosity, allow_zero=False)
    sw = (a * rw / (porosity**m * rt)) ** (1 / n)
    return CalculationResult(
        name="Water saturation (Archie)",
        equation_latex=r"S_w = \left(\frac{a\,R_w}{\phi^m\,R_t}\right)^{1/n}",
        inputs={
            "R_t": Quantity(rt, "ohm-m", "True formation resistivity"),
            "R_w": Quantity(rw, "ohm-m", "Formation water resistivity"),
            "phi": Quantity(porosity, "fraction", "Porosity"),
            "a": Quantity(a, "-", "Tortuosity factor"),
            "m": Quantity(m, "-", "Cementation exponent"),
            "n": Quantity(n, "-", "Saturation exponent"),
        },
        value=min(sw, 1.0),
        unit="fraction",
        steps=(
            f"phi^m = {porosity}^{m} = {porosity**m:.5f}",
            f"(a Rw)/(phi^m Rt) = {a * rw:.4f} / {porosity**m * rt:.5f} = "
            f"{a * rw / (porosity**m * rt):.5f}",
            f"Sw = {a * rw / (porosity**m * rt):.5f}^(1/{n}) = {sw:.4f}",
        ),
        assumptions=(
            "Clean (shale-free) formation",
            "a, m, n defaults are for consolidated sandstone; calibrate with core data",
        )
        + (("Computed Sw > 1 was capped at 1.0 (water zone or wrong inputs)",) if sw > 1 else ()),
        reference="Archie (1942)",
    )


def volumetric_ooip(
    area_acres: float,
    thickness_ft: float,
    porosity: float,
    water_saturation: float,
    bo_rb_stb: float,
) -> CalculationResult:
    """N = 7758 A h phi (1 - Sw) / Bo  (STB)."""
    require_positive(area_acres=area_acres, thickness_ft=thickness_ft, bo_rb_stb=bo_rb_stb)
    _fraction("porosity", porosity, allow_zero=False)
    _fraction("water_saturation", water_saturation)
    n = ACRE_FT_TO_BBL * area_acres * thickness_ft * porosity * (1 - water_saturation) / bo_rb_stb
    pv = ACRE_FT_TO_BBL * area_acres * thickness_ft * porosity
    return CalculationResult(
        name="Original oil in place (volumetric)",
        equation_latex=r"N = \frac{7758\,A\,h\,\phi\,(1 - S_{wi})}{B_{oi}}",
        inputs={
            "A": Quantity(area_acres, "acres", "Drainage area"),
            "h": Quantity(thickness_ft, "ft", "Net pay thickness"),
            "phi": Quantity(porosity, "fraction", "Porosity"),
            "S_wi": Quantity(water_saturation, "fraction", "Initial water saturation"),
            "B_oi": Quantity(bo_rb_stb, "rb/STB", "Initial oil formation volume factor"),
        },
        value=n,
        unit="STB",
        steps=(
            f"Pore volume = 7758 x {area_acres:g} x {thickness_ft:g} x {porosity} = {pv:,.0f} rb",
            f"Hydrocarbon pore volume = {pv:,.0f} x (1 - {water_saturation}) = "
            f"{pv * (1 - water_saturation):,.0f} rb",
            f"N = {pv * (1 - water_saturation):,.0f} / {bo_rb_stb} = {n:,.0f} STB",
        ),
        assumptions=("Average properties represent the whole volume", "1 acre-ft = 7,758 bbl"),
        reference="Craft and Hawkins (2015), Ch. 2",
    )
