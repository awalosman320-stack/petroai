"""Registry of every validated calculation.

Each entry describes inputs once (name, label, field unit, default, valid range). The
calculator forms, SI conversion and Claude's tool definitions are all generated from here,
so they always agree with the functions themselves.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from petroai.engineering.drilling import equations as drill
from petroai.engineering.fluids import pvt
from petroai.engineering.pressure import equations as press
from petroai.engineering.production import ipr
from petroai.engineering.reservoir import flow, rock
from petroai.engineering.results import CalculationResult
from petroai.units.conversions import field_to_si, si_label, si_to_field


@dataclass(frozen=True)
class Param:
    name: str  # function argument name
    label: str
    unit: str  # field unit as used by the function
    default: float
    minimum: float | None = None
    maximum: float | None = None
    help: str = ""
    choices: tuple[str, ...] = ()  # for text parameters


@dataclass(frozen=True)
class Calculator:
    key: str
    name: str
    category: str
    description: str
    function: Callable[..., CalculationResult]
    params: tuple[Param, ...]
    result_unit: str  # field unit of the main result

    def run(self, **values: Any) -> CalculationResult:
        return self.function(**values)

    def run_si(self, **si_values: Any) -> tuple[CalculationResult, float, str]:
        """Inputs in SI; returns (field-unit result, value in SI, SI unit label)."""
        field_values = {
            p.name: (
                si_to_field(float(si_values[p.name]), p.unit)
                if not p.choices
                else si_values[p.name]
            )
            for p in self.params
        }
        result = self.function(**field_values)
        return result, field_to_si(result.value, self.result_unit), si_label(self.result_unit)

    def defaults(self) -> dict[str, Any]:
        return {p.name: (p.choices[0] if p.choices else p.default) for p in self.params}

    def search_text(self) -> str:
        return f"{self.name} {self.category} {self.description}".lower()


P = Param
CALCULATORS: tuple[Calculator, ...] = (
    # --- Drilling -----------------------------------------------------------------------
    Calculator(
        "hydrostatic_pressure",
        "Hydrostatic pressure",
        "Drilling",
        "Pressure of a static mud column: P = 0.052 x MW x TVD.",
        drill.hydrostatic_pressure,
        (
            P("mud_weight_ppg", "Mud weight", "ppg", 10.0, 0.1, 25.0),
            P("tvd_ft", "True vertical depth", "ft", 10_000.0, 0.0, 50_000.0),
        ),
        "psi",
    ),
    Calculator(
        "ecd",
        "Equivalent circulating density",
        "Drilling",
        "Effective mud density while circulating, including annular friction.",
        drill.equivalent_circulating_density,
        (
            P("mud_weight_ppg", "Mud weight", "ppg", 10.0, 0.1, 25.0),
            P("annular_pressure_loss_psi", "Annular pressure loss", "psi", 200.0, 0.0),
            P("tvd_ft", "True vertical depth", "ft", 10_000.0, 1.0, 50_000.0),
        ),
        "ppg",
    ),
    Calculator(
        "mse",
        "Mechanical specific energy",
        "Drilling",
        "Energy to remove a unit volume of rock (Teale). Tracks drilling efficiency.",
        drill.mechanical_specific_energy,
        (
            P("wob_lbf", "Weight on bit", "lbf", 20_000.0, 0.0),
            P("bit_diameter_in", "Bit diameter", "in", 8.5, 1.0, 36.0),
            P("torque_ftlbf", "Torque", "ft*lbf", 10_000.0, 0.0),
            P("rpm", "Rotary speed", "rpm", 120.0, 0.0, 400.0),
            P("rop_ft_hr", "Rate of penetration", "ft/hr", 50.0, 0.01),
        ),
        "psi",
    ),
    Calculator(
        "d_exponent",
        "d-exponent",
        "Drilling",
        "Normalised drillability (Jorden and Shirley); a falling trend in shale "
        "suggests rising pore pressure.",
        drill.d_exponent,
        (
            P("rop_ft_hr", "Rate of penetration", "ft/hr", 30.0, 0.01),
            P("rpm", "Rotary speed", "rpm", 100.0, 1.0),
            P("wob_lbf", "Weight on bit", "lbf", 30_000.0, 1.0),
            P("bit_diameter_in", "Bit diameter", "in", 12.25, 1.0, 36.0),
        ),
        "dimensionless",
    ),
    Calculator(
        "corrected_d_exponent",
        "Corrected d-exponent",
        "Drilling",
        "d-exponent corrected for mud weight (Rehm and McClendon).",
        drill.corrected_d_exponent,
        (
            P("d", "d-exponent", "dimensionless", 1.5, 0.01),
            P("normal_gradient_ppg", "Normal pore pressure gradient", "ppg", 9.0, 7.0, 12.0),
            P("ecd_ppg", "ECD", "ppg", 10.5, 1.0, 25.0),
        ),
        "dimensionless",
    ),
    # --- Pressure -----------------------------------------------------------------------
    Calculator(
        "pressure_gradient",
        "Pressure gradient and EMW",
        "Pressure",
        "Pressure gradient and equivalent mud weight for a pressure at depth.",
        press.pressure_gradient,
        (
            P("pressure_psi", "Pressure", "psi", 5_200.0, 0.0),
            P("tvd_ft", "True vertical depth", "ft", 10_000.0, 1.0),
        ),
        "psi/ft",
    ),
    Calculator(
        "eaton",
        "Eaton pore pressure",
        "Pressure",
        "Pore pressure gradient from a log's departure from its normal compaction trend.",
        press.eaton_pore_pressure,
        (
            P("overburden_gradient", "Overburden gradient", "psi/ft", 1.0, 0.5, 1.3),
            P("normal_gradient", "Normal pore pressure gradient", "psi/ft", 0.465, 0.4, 0.55),
            P("observed", "Observed log value", "log unit", 1.0, 1e-6),
            P("normal_trend", "Normal trend value", "log unit", 2.0, 1e-6),
            P("method", "Log type", "", 0.0, choices=("resistivity", "sonic", "dc_exponent")),
        ),
        "psi/ft",
    ),
    # --- Rock ---------------------------------------------------------------------------
    Calculator(
        "porosity_density",
        "Porosity from density log",
        "Rock properties",
        "Porosity from bulk density with matrix and fluid densities.",
        rock.porosity_density_log,
        (
            P("bulk_density", "Bulk density", "g/cm3", 2.40, 1.0, 3.2),
            P(
                "matrix_density",
                "Matrix density",
                "g/cm3",
                2.65,
                2.0,
                3.2,
                "Sandstone 2.65, limestone 2.71, dolomite 2.87",
            ),
            P("fluid_density", "Fluid density", "g/cm3", 1.0, 0.5, 1.3),
        ),
        "fraction",
    ),
    Calculator(
        "core_permeability",
        "Core permeability (Darcy)",
        "Rock properties",
        "Absolute permeability from a steady-state core flood, in Darcy units.",
        rock.core_permeability,
        (
            P("flow_rate_cc_s", "Flow rate", "cm3/s", 0.5, 1e-6),
            P("viscosity_cp", "Viscosity", "cP", 1.0, 0.01),
            P("length_cm", "Core length", "cm", 5.0, 0.1),
            P("area_cm2", "Cross-sectional area", "cm2", 2.0, 0.01),
            P("pressure_drop_atm", "Pressure drop", "atm", 1.0, 1e-6),
        ),
        "md",
    ),
    Calculator(
        "archie",
        "Water saturation (Archie)",
        "Rock properties",
        "Water saturation of a clean formation from resistivity logs.",
        rock.archie_water_saturation,
        (
            P("rt", "True resistivity Rt", "ohm-m", 20.0, 0.01),
            P("rw", "Water resistivity Rw", "ohm-m", 0.05, 0.001),
            P("porosity", "Porosity", "fraction", 0.20, 0.01, 0.5),
            P("a", "Tortuosity a", "-", 1.0, 0.3, 2.0),
            P("m", "Cementation m", "-", 2.0, 1.0, 3.5),
            P("n", "Saturation n", "-", 2.0, 1.0, 3.5),
        ),
        "fraction",
    ),
    Calculator(
        "ooip",
        "Oil in place (volumetric)",
        "Rock properties",
        "Original oil in place: N = 7758 A h phi (1 - Sw) / Bo.",
        rock.volumetric_ooip,
        (
            P("area_acres", "Area", "acres", 640.0, 0.1),
            P("thickness_ft", "Net pay", "ft", 50.0, 0.1),
            P("porosity", "Porosity", "fraction", 0.20, 0.01, 0.5),
            P("water_saturation", "Water saturation", "fraction", 0.25, 0.0, 0.99),
            P("bo_rb_stb", "Boi", "rb/STB", 1.2, 1.0, 3.0),
        ),
        "STB",
    ),
    # --- Flow ---------------------------------------------------------------------------
    Calculator(
        "darcy_linear",
        "Linear flow (Darcy)",
        "Reservoir flow",
        "Steady linear flow through porous media.",
        flow.darcy_linear,
        (
            P("k_md", "Permeability", "md", 100.0, 1e-4),
            P("area_ft2", "Flow area", "ft2", 5000.0, 0.01),
            P("dp_psi", "Pressure drop", "psi", 500.0, 0.0),
            P("mu_cp", "Viscosity", "cP", 1.0, 0.01),
            P("length_ft", "Length", "ft", 1000.0, 0.01),
            P("b_rb_stb", "FVF", "rb/STB", 1.0, 1.0, 3.0),
        ),
        "STB/d",
    ),
    Calculator(
        "radial_steady",
        "Radial inflow (steady state)",
        "Reservoir flow",
        "Oil rate into a well with constant pressure at the drainage boundary.",
        flow.radial_steady_state,
        (
            P("k_md", "Permeability", "md", 50.0, 1e-4),
            P("h_ft", "Net pay", "ft", 30.0, 0.1),
            P("pe_psi", "Boundary pressure pe", "psi", 2000.0, 1.0),
            P("pwf_psi", "Flowing pressure pwf", "psi", 1000.0, 0.0),
            P("mu_cp", "Oil viscosity", "cP", 1.5, 0.01),
            P("b_rb_stb", "Bo", "rb/STB", 1.2, 1.0, 3.0),
            P("re_ft", "Drainage radius", "ft", 1000.0, 1.0),
            P("rw_ft", "Wellbore radius", "ft", 0.328, 0.01, 3.0),
            P("skin", "Skin", "-", 0.0, -6.0, 200.0),
        ),
        "STB/d",
    ),
    Calculator(
        "radial_pss",
        "Radial inflow (pseudo-steady state)",
        "Reservoir flow",
        "Oil rate and productivity index in a bounded, depleting drainage area.",
        flow.radial_pseudo_steady_state,
        (
            P("k_md", "Permeability", "md", 50.0, 1e-4),
            P("h_ft", "Net pay", "ft", 30.0, 0.1),
            P("p_avg_psi", "Average reservoir pressure", "psi", 2000.0, 1.0),
            P("pwf_psi", "Flowing pressure pwf", "psi", 1000.0, 0.0),
            P("mu_cp", "Oil viscosity", "cP", 1.5, 0.01),
            P("b_rb_stb", "Bo", "rb/STB", 1.2, 1.0, 3.0),
            P("re_ft", "Drainage radius", "ft", 1000.0, 1.0),
            P("rw_ft", "Wellbore radius", "ft", 0.328, 0.01, 3.0),
            P("skin", "Skin", "-", 0.0, -6.0, 200.0),
        ),
        "STB/d",
    ),
    Calculator(
        "productivity_index",
        "Productivity index",
        "Reservoir flow",
        "J = q / (p_avg - pwf) and straight-line absolute open flow.",
        flow.productivity_index,
        (
            P("rate_stb_d", "Oil rate", "STB/d", 500.0, 0.01),
            P("p_avg_psi", "Average reservoir pressure", "psi", 3000.0, 1.0),
            P("pwf_psi", "Flowing pressure", "psi", 2000.0, 0.0),
        ),
        "STB/d/psi",
    ),
    Calculator(
        "skin_dp",
        "Skin pressure drop",
        "Reservoir flow",
        "Extra pressure drop near the wellbore caused by damage (S > 0).",
        flow.skin_pressure_drop,
        (
            P("rate_stb_d", "Rate", "STB/d", 300.0),
            P("mu_cp", "Viscosity", "cP", 1.5, 0.01),
            P("b_rb_stb", "FVF", "rb/STB", 1.25, 1.0, 3.0),
            P("k_md", "Permeability", "md", 60.0, 1e-4),
            P("h_ft", "Net pay", "ft", 15.0, 0.1),
            P("skin", "Skin", "-", 5.0, -6.0, 200.0),
        ),
        "psi",
    ),
    Calculator(
        "line_source",
        "Transient pressure (line source)",
        "Reservoir flow",
        "Pressure at radius r and time t around a well producing at constant rate "
        "(radial diffusivity, Ei solution).",
        flow.line_source,
        (
            P("pi_psi", "Initial pressure", "psi", 4000.0, 1.0),
            P("q_stb_d", "Rate", "STB/d", 300.0, 0.01),
            P("b_rb_stb", "Bo", "rb/STB", 1.25, 1.0, 3.0),
            P("mu_cp", "Viscosity", "cP", 1.5, 0.01),
            P("k_md", "Permeability", "md", 60.0, 1e-4),
            P("h_ft", "Net pay", "ft", 15.0, 0.1),
            P("phi", "Porosity", "fraction", 0.15, 0.01, 0.45),
            P("ct_per_psi", "Total compressibility", "1/psi", 12e-6, 1e-8, 1e-3),
            P("r_ft", "Radius", "ft", 10.0, 0.01),
            P("t_hr", "Time", "hr", 10.0, 1e-4),
            P("rw_ft", "Wellbore radius", "ft", 0.25, 0.01, 3.0),
        ),
        "psi",
    ),
    # --- Fluids -------------------------------------------------------------------------
    Calculator(
        "bubble_point",
        "Bubble-point pressure (Standing)",
        "Fluid properties",
        "Bubble point from solution GOR, oil and gas gravity and temperature.",
        pvt.bubble_point,
        (
            P("rs_scf_stb", "Solution GOR", "scf/STB", 600.0, 1.0),
            P("api", "Oil gravity", "deg API", 35.0, 5.0, 70.0),
            P("temperature_f", "Temperature", "deg F", 200.0, 40.0, 400.0),
            P("gas_gravity", "Gas gravity", "air = 1", 0.8, 0.55, 1.5),
        ),
        "psia",
    ),
    Calculator(
        "oil_properties",
        "Oil PVT (Bo, Rs, viscosity)",
        "Fluid properties",
        "Oil formation volume factor, solution GOR and viscosity at a pressure.",
        pvt.oil_properties,
        (
            P("pressure_psia", "Pressure", "psia", 3000.0, 14.7),
            P("api", "Oil gravity", "deg API", 35.0, 5.0, 70.0),
            P("temperature_f", "Temperature", "deg F", 200.0, 40.0, 400.0),
            P("gas_gravity", "Gas gravity", "air = 1", 0.8, 0.55, 1.5),
            P("rsb_scf_stb", "Solution GOR at bubble point", "scf/STB", 600.0, 1.0),
        ),
        "rb/STB",
    ),
    Calculator(
        "gas_fvf",
        "Gas formation volume factor",
        "Fluid properties",
        "Bg = 0.02827 z T / p.",
        pvt.gas_fvf,
        (
            P("z", "Gas deviation factor z", "-", 0.85, 0.2, 2.0),
            P("temperature_f", "Temperature", "deg F", 200.0, -40.0, 500.0),
            P("pressure_psia", "Pressure", "psia", 2000.0, 14.7),
        ),
        "ft3/scf",
    ),
    # --- Production ---------------------------------------------------------------------
    Calculator(
        "ipr",
        "Maximum rate from a well test (Vogel / composite IPR)",
        "Production",
        "q_max and productivity from one test point; set pb >= pr for a saturated reservoir.",
        ipr.ipr_from_test,
        (
            P("pr_psi", "Average reservoir pressure", "psi", 4000.0, 1.0),
            P("q_test", "Test oil rate", "STB/d", 1500.0, 0.01),
            P("pwf_test", "Test flowing pressure", "psi", 2000.0, 0.0),
            P("pb_psi", "Bubble-point pressure", "psi", 3000.0, 0.0),
        ),
        "STB/d",
    ),
)

BY_KEY: dict[str, Calculator] = {c.key: c for c in CALCULATORS}
CATEGORIES: tuple[str, ...] = tuple(dict.fromkeys(c.category for c in CALCULATORS))


def search(text: str, category: str | None = None) -> list[Calculator]:
    words = text.lower().split()
    return [
        c
        for c in CALCULATORS
        if (category in (None, "All") or c.category == category)
        and all(w in c.search_text() for w in words)
    ]
