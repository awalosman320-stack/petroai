"""Reservoir Engineering page: validated calculations with equations, steps and units."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from components.charts import material_balance_figure, multi_line_figure, small_multiples_figure
from components.disclaimers import safety_notice
from components.layout import page_header
from components.result_cards import result_card
from page_registry import get_module
from petroai.engineering.fluids import pvt
from petroai.engineering.reservoir import flow, rock
from petroai.engineering.reservoir.material_balance import havlena_odeh
from petroai.engineering.results import CalculationError, CalculationResult

page_header(get_module("reservoir"))
st.caption(
    "All values in US field units. Every number below comes from a validated Python "
    "function; inputs, steps, assumptions and references are shown with each result."
)


def show(key: str, compute: object) -> None:
    """Run a calculation and render it, turning invalid inputs into a clear message."""
    try:
        result: CalculationResult = compute()  # type: ignore[operator]
    except CalculationError as exc:
        st.error(f"Invalid input: {exc}", icon=":material/error:")
        return
    result_card(result, key)


tab_rock, tab_flow, tab_diff, tab_pvt, tab_mb = st.tabs(
    ["Rock & volumetrics", "Flow & productivity", "Radial diffusivity", "PVT", "Material balance"]
)

# --- Rock & volumetrics ---------------------------------------------------------------------
with tab_rock:
    calc = st.radio(
        "Calculation",
        [
            "Porosity (density log)",
            "Core permeability",
            "Water saturation (Archie)",
            "Oil in place (volumetric)",
        ],
        horizontal=True,
        key="rock_calc",
    )
    c1, c2, c3 = st.columns(3)
    if calc == "Porosity (density log)":
        rhob = c1.number_input("Bulk density, rho_b (g/cm3)", 1.5, 3.0, 2.40, 0.01)
        rhoma = c2.number_input(
            "Matrix density, rho_ma (g/cm3)",
            2.0,
            3.2,
            2.65,
            0.01,
            help="Sandstone 2.65, limestone 2.71, dolomite 2.87",
        )
        rhof = c3.number_input("Fluid density, rho_f (g/cm3)", 0.5, 1.3, 1.0, 0.01)
        show("por", lambda: rock.porosity_density_log(rhob, rhoma, rhof))
    elif calc == "Core permeability":
        q = c1.number_input("Flow rate (cm3/s)", 0.0001, 100.0, 0.5, format="%.4f")
        mu = c2.number_input("Viscosity (cP)", 0.01, 1000.0, 1.0)
        length = c3.number_input("Core length (cm)", 0.1, 100.0, 5.0)
        area = c1.number_input("Cross-sectional area (cm2)", 0.1, 100.0, 2.0)
        dp = c2.number_input("Pressure drop (atm)", 0.001, 100.0, 1.0, format="%.3f")
        show("perm", lambda: rock.core_permeability(q, mu, length, area, dp))
    elif calc == "Water saturation (Archie)":
        rt = c1.number_input("True resistivity, Rt (ohm-m)", 0.01, 10_000.0, 20.0)
        rw = c2.number_input("Water resistivity, Rw (ohm-m)", 0.001, 10.0, 0.05, format="%.3f")
        phi = c3.number_input("Porosity (fraction)", 0.01, 0.5, 0.20)
        a = c1.number_input("a (tortuosity)", 0.3, 2.0, 1.0)
        m = c2.number_input("m (cementation)", 1.0, 3.5, 2.0)
        n = c3.number_input("n (saturation)", 1.0, 3.5, 2.0)
        show("archie", lambda: rock.archie_water_saturation(rt, rw, phi, a, m, n))
    else:
        area = c1.number_input("Area (acres)", 1.0, 1e6, 640.0)
        h = c2.number_input("Net pay, h (ft)", 1.0, 2000.0, 50.0)
        phi = c3.number_input("Porosity (fraction)", 0.01, 0.5, 0.20, key="ooip_phi")
        sw = c1.number_input("Water saturation, Swi (fraction)", 0.0, 0.99, 0.25)
        bo = c2.number_input("Boi (rb/STB)", 1.0, 3.0, 1.20)
        show("ooip", lambda: rock.volumetric_ooip(area, h, phi, sw, bo))

# --- Flow & productivity ---------------------------------------------------------------------
with tab_flow:
    calc = st.radio(
        "Calculation",
        [
            "Radial inflow (steady state)",
            "Radial inflow (pseudo-steady state)",
            "Linear Darcy flow",
            "Productivity index",
            "Skin pressure drop",
        ],
        horizontal=True,
        key="flow_calc",
    )
    c1, c2, c3 = st.columns(3)
    if calc.startswith("Radial"):
        k = c1.number_input("Permeability, k (md)", 0.001, 100_000.0, 50.0)
        h = c2.number_input("Net pay, h (ft)", 1.0, 2000.0, 30.0, key="f_h")
        pe = c3.number_input("pe or average pressure (psi)", 1.0, 20_000.0, 2000.0)
        pwf = c1.number_input("pwf (psi)", 0.0, 20_000.0, 1000.0)
        mu = c2.number_input("Oil viscosity (cP)", 0.01, 10_000.0, 1.5, key="f_mu")
        bo = c3.number_input("Bo (rb/STB)", 1.0, 3.0, 1.2, key="f_bo")
        re = c1.number_input("Drainage radius, re (ft)", 10.0, 50_000.0, 1000.0)
        rw = c2.number_input("Wellbore radius, rw (ft)", 0.05, 2.0, 0.328, format="%.3f")
        skin = c3.number_input("Skin, S", -6.0, 100.0, 0.0)
        fn = (
            flow.radial_steady_state
            if "steady state)" in calc and "pseudo" not in calc
            else flow.radial_pseudo_steady_state
        )
        show("radial", lambda: fn(k, h, pe, pwf, mu, bo, re, rw, skin))
    elif calc == "Linear Darcy flow":
        k = c1.number_input("Permeability, k (md)", 0.001, 100_000.0, 100.0, key="l_k")
        area = c2.number_input("Flow area (ft2)", 1.0, 1e7, 5000.0)
        dp = c3.number_input("Pressure drop (psi)", 0.0, 20_000.0, 500.0)
        mu = c1.number_input("Viscosity (cP)", 0.01, 10_000.0, 1.0, key="l_mu")
        length = c2.number_input("Length (ft)", 1.0, 1e6, 1000.0)
        b = c3.number_input("FVF (rb/STB)", 1.0, 3.0, 1.0, key="l_b")
        show("linear", lambda: flow.darcy_linear(k, area, dp, mu, length, b))
    elif calc == "Productivity index":
        q = c1.number_input("Oil rate (STB/d)", 0.1, 100_000.0, 500.0)
        pavg = c2.number_input("Average reservoir pressure (psi)", 1.0, 20_000.0, 3000.0)
        pwf = c3.number_input("pwf (psi)", 0.0, 20_000.0, 2000.0, key="pi_pwf")
        show("pi", lambda: flow.productivity_index(q, pavg, pwf))
    else:
        q = c1.number_input("Rate (STB/d)", 0.1, 100_000.0, 300.0, key="s_q")
        mu = c2.number_input("Viscosity (cP)", 0.01, 10_000.0, 1.5, key="s_mu")
        b = c3.number_input("FVF (rb/STB)", 1.0, 3.0, 1.25, key="s_b")
        k = c1.number_input("Permeability (md)", 0.001, 100_000.0, 60.0, key="s_k")
        h = c2.number_input("Net pay (ft)", 1.0, 2000.0, 15.0, key="s_h")
        s = c3.number_input("Skin", -6.0, 100.0, 5.0, key="s_s")
        show("skin", lambda: flow.skin_pressure_drop(q, mu, b, k, h, s))

# --- Radial diffusivity -----------------------------------------------------------------------
with tab_diff:
    st.markdown(
        "Transient pressure around a well producing at constant rate in an "
        "infinite-acting reservoir (line-source / Ei solution of the radial "
        "diffusivity equation)."
    )
    st.latex(
        r"\frac{1}{r}\frac{\partial}{\partial r}\left(r\frac{\partial p}{\partial r}\right)"
        r" = \frac{\phi\,\mu\,c_t}{0.0002637\,k}\frac{\partial p}{\partial t}"
    )
    c1, c2, c3, c4 = st.columns(4)
    pi_ = c1.number_input("Initial pressure (psi)", 100.0, 20_000.0, 4000.0)
    q = c2.number_input("Rate (STB/d)", 1.0, 50_000.0, 300.0, key="d_q")
    b = c3.number_input("Bo (rb/STB)", 1.0, 3.0, 1.25, key="d_b")
    mu = c4.number_input("Viscosity (cP)", 0.01, 1000.0, 1.5, key="d_mu")
    k = c1.number_input("Permeability (md)", 0.01, 10_000.0, 60.0, key="d_k")
    h = c2.number_input("Net pay (ft)", 1.0, 1000.0, 15.0, key="d_h")
    phi = c3.number_input("Porosity (fraction)", 0.01, 0.45, 0.15, key="d_phi")
    ct = c4.number_input("Total compressibility (1/psi)", 1e-7, 1e-3, 12e-6, format="%.2e")
    rw = c1.number_input("rw (ft)", 0.05, 2.0, 0.25, key="d_rw")
    re = c2.number_input("re (ft, for validity check)", 100.0, 50_000.0, 3000.0, key="d_re")
    r_pt = c3.number_input("Radius for result (ft)", 0.05, 50_000.0, 10.0)
    t_pt = c4.number_input("Time for result (hr)", 0.001, 100_000.0, 10.0)
    show("line_source", lambda: flow.line_source(pi_, q, b, mu, k, h, phi, ct, r_pt, t_pt, rw, re))

    radii = np.logspace(np.log10(rw), np.log10(re), 80)
    times = [1.0, 10.0, 100.0]
    profiles = {
        f"t = {t:g} hr": flow.line_source_pressure(pi_, q, b, mu, k, h, phi, ct, radii, t).tolist()
        for t in times
    }
    st.plotly_chart(
        multi_line_figure(
            radii.tolist(), profiles, "Radius (ft, log scale)", "Pressure (psi)", log_x=True
        ),
        width="stretch",
    )
    st.caption(
        "The pressure disturbance spreads outward with time; near the well the "
        "pressure falls with log(time) once x < 0.01 (the semilog straight line "
        "used in well testing)."
    )

# --- PVT ----------------------------------------------------------------------------------------
with tab_pvt:
    c1, c2, c3, c4 = st.columns(4)
    api = c1.number_input("Oil gravity (deg API)", 10.0, 70.0, 35.0)
    temp = c2.number_input("Temperature (deg F)", 60.0, 400.0, 200.0)
    gg = c3.number_input("Gas gravity (air = 1)", 0.55, 1.5, 0.80)
    rsb = c4.number_input("Rs at bubble point (scf/STB)", 10.0, 3000.0, 600.0)
    p_eval = c1.number_input("Pressure to evaluate (psia)", 14.7, 15_000.0, 3000.0)
    show("pb", lambda: pvt.bubble_point(rsb, api, temp, gg))
    show("oilprops", lambda: pvt.oil_properties(p_eval, api, temp, gg, rsb))
    try:
        pressures = np.linspace(100, max(5000.0, p_eval * 1.3), 120).tolist()
        pb, pts = pvt.black_oil_table(pressures, api, temp, gg, rsb)
        st.plotly_chart(
            small_multiples_figure(
                pressures,
                {
                    "Rs (scf/STB)": [p.rs for p in pts],
                    "Bo (rb/STB)": [p.bo for p in pts],
                    "Oil viscosity (cP)": [p.mu_o for p in pts],
                },
                "Pressure (psia)",
                pb,
                f"pb = {pb:,.0f} psia",
            ),
            width="stretch",
        )
    except CalculationError as exc:
        st.error(str(exc))

# --- Material balance ----------------------------------------------------------------------------
with tab_mb:
    st.markdown(
        "Havlena-Odeh straight line: **F = N (Eo + m Eg + Efw)**. Enter pressure, "
        "cumulative production and PVT at each survey. The slope of F vs Et is the "
        "original oil in place, N."
    )
    c1, c2, c3, c4 = st.columns(4)
    boi = c1.number_input("Boi (rb/STB)", 1.0, 3.0, 1.40)
    rsi = c2.number_input("Rsi (scf/STB)", 0.0, 3000.0, 700.0)
    bgi = c3.number_input("Bgi (rb/scf)", 1e-5, 0.05, 0.0008, format="%.5f")
    m_cap = c4.number_input("Gas cap ratio, m", 0.0, 5.0, 0.0)
    swi = c1.number_input("Swi (fraction)", 0.0, 0.9, 0.2, key="mb_swi")
    cw = c2.number_input("cw (1/psi)", 0.0, 1e-4, 3e-6, format="%.1e")
    cf = c3.number_input("cf (1/psi)", 0.0, 1e-4, 4e-6, format="%.1e")
    example = pd.DataFrame(
        {
            "pressure": [3500, 3200, 2900, 2600, 2300],
            "np": [0.0, 219_000.0, 436_000.0, 649_000.0, 859_000.0],
            "rp": [700, 900, 1100, 1300, 1500],
            "bo": [1.40, 1.38, 1.36, 1.34, 1.32],
            "rs": [700, 640, 580, 520, 460],
            "bg": [0.0008, 0.00088, 0.00097, 0.00108, 0.00122],
        }
    )
    st.caption(
        "Columns: pressure (psia), np (cumulative STB), rp (cumulative GOR, scf/STB), "
        "bo (rb/STB), rs (scf/STB), bg (rb/scf). The starting rows are an illustrative "
        "synthetic example - replace them with your data."
    )
    table = st.data_editor(
        example,
        num_rows="dynamic",
        width="stretch",
        key="mb_table",
        column_config={
            "bg": st.column_config.NumberColumn("bg", format="%.5f"),
            "bo": st.column_config.NumberColumn("bo", format="%.4f"),
        },
    )
    try:
        mb = havlena_odeh(table.dropna(), boi, rsi, bgi, swi, cw, cf, m_cap)
    except CalculationError as exc:
        st.error(str(exc))
    else:
        c1, c2 = st.columns(2)
        c1.metric("Original oil in place, N", f"{mb.n_stb:,.0f} STB")
        c2.metric("Straight-line fit, R²", f"{mb.r2:.4f}")
        fit = mb.table[mb.table["np"] > 0]
        st.plotly_chart(
            material_balance_figure(fit["Et"].tolist(), fit["F"].tolist(), mb.n_stb),
            width="stretch",
        )
        st.dataframe(
            mb.table[["pressure", "F", "Eo", "Eg", "Efw", "Et"]].round(6),
            width="stretch",
            hide_index=True,
        )
        for note in mb.notes:
            st.caption(note)

st.divider()
safety_notice(compact=True)
