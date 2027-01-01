"""Engineering Calculator page: searchable validated calculators, unit converter, and
questions answered by Claude through the same validated functions."""

from __future__ import annotations

import math

import streamlit as st

from components.disclaimers import safety_notice
from components.layout import page_header
from components.result_cards import result_card
from page_registry import get_module
from petroai.ai.client import ClaudeClient
from petroai.ai.errors import AssistantError
from petroai.ai.prompts_loader import load_prompt
from petroai.ai.tools import answer_with_tools
from petroai.config.settings import get_settings
from petroai.engineering.registry import CALCULATORS, CATEGORIES, Calculator, Param, search
from petroai.engineering.results import CalculationError
from petroai.units.conversions import CONVERTER_UNITS, convert_named, field_to_si, si_label

page_header(get_module("calculator"))
unit_system = st.session_state.get("unit_system", "Field")
st.caption(
    f"Unit system: **{unit_system}** (change it in the sidebar). Every result comes from "
    f"a validated Python function; {len(CALCULATORS)} calculators available."
)

tab_calc, tab_convert, tab_ask = st.tabs(["Calculators", "Unit converter", "Ask with calculations"])


def _step(value: float) -> float:
    if value == 0:
        return 0.01
    return float(10 ** (math.floor(math.log10(abs(value))) - 1))


def _input(calc: Calculator, p: Param, si: bool) -> float | str:
    key = f"calc_{calc.key}_{p.name}_{unit_system}"
    if p.choices:
        return st.selectbox(p.label, p.choices, key=key)
    conv = (lambda v: field_to_si(v, p.unit)) if si else (lambda v: v)
    unit = si_label(p.unit) if si else p.unit
    default = conv(p.default)
    small = 0 < abs(default) < 0.01
    return st.number_input(
        f"{p.label} ({unit})" if unit not in ("", "-") else p.label,
        min_value=None if p.minimum is None else conv(p.minimum),
        max_value=None if p.maximum is None else conv(p.maximum),
        value=default,
        step=_step(default),
        format="%.3e" if small else "%.4f",
        help=p.help or None,
        key=key,
    )


# --- Calculators -----------------------------------------------------------------------------
with tab_calc:
    c1, c2 = st.columns([2, 1])
    query = c1.text_input("Search calculators", placeholder="e.g. pressure, inflow, porosity")
    category = c2.selectbox("Category", ["All", *CATEGORIES])
    matches = search(query, category)
    if not matches:
        st.info(
            "No calculator matches. Try another word, or ask on the 'Ask with calculations' tab."
        )
    else:
        calc = st.selectbox(
            "Calculator", matches, format_func=lambda c: f"{c.name}  ·  {c.category}"
        )
        st.caption(calc.description)
        si = unit_system == "SI"
        cols = st.columns(3)
        values = {}
        for i, p in enumerate(calc.params):
            with cols[i % 3]:
                values[p.name] = _input(calc, p, si)
        try:
            if si:
                result, value_si, unit_si = calc.run_si(**values)
                st.success(
                    f"**{result.name} = {value_si:,.6g} {unit_si}**  \nCalculated with "
                    "the published field-unit equation after converting your SI inputs; "
                    "the working below is shown in field units.",
                    icon=":material/calculate:",
                )
            else:
                result = calc.run(**values)
        except CalculationError as exc:
            st.error(f"Invalid input: {exc}", icon=":material/error:")
        else:
            result_card(result, f"calc_{calc.key}")

# --- Unit converter ----------------------------------------------------------------------------
with tab_convert:
    quantity = st.selectbox("Quantity", list(CONVERTER_UNITS))
    labels = list(CONVERTER_UNITS[quantity])
    c1, c2, c3 = st.columns([2, 1, 1])
    value = c1.number_input("Value", value=1.0, format="%.6g", key=f"conv_val_{quantity}")
    src = c2.selectbox("From", labels, key=f"conv_src_{quantity}")
    dst = c3.selectbox("To", labels, index=min(1, len(labels) - 1), key=f"conv_dst_{quantity}")
    converted = convert_named(value, quantity, src, dst)
    st.metric(f"{value:,.6g} {src} =", f"{converted:,.6g} {dst}")
    st.caption(
        "Barrels are oilfield barrels (42 US gallons = 0.158987 m3). Gas volumes are at "
        "standard conditions; scf and m3 are converted by volume only."
    )

# --- Ask with calculations ---------------------------------------------------------------------
with tab_ask:
    st.markdown(
        "Ask a numerical question. Claude chooses the calculation and inputs; "
        "PETROAI's validated functions compute every number; each number in the "
        "answer is then checked against your question and the calculation results."
    )
    settings = get_settings()
    if not settings.has_api_key:
        st.info("Add a Claude API key to .env to enable this tab.")
    else:
        question = st.text_area(
            "Question",
            height=100,
            placeholder="e.g. What is the hydrostatic pressure of 12.5 ppg mud at 9,800 ft TVD, "
            "and what EMW is that in kg/m3?",
        )
        if st.button(
            "Calculate and explain",
            type="primary",
            disabled=not question.strip(),
            icon=":material/function:",
        ):
            with st.spinner("Working..."):
                try:
                    answer = answer_with_tools(ClaudeClient(settings), question, load_prompt())
                except AssistantError as exc:
                    st.error(exc.user_message)
                else:
                    st.session_state["calc_answer"] = answer
        answer = st.session_state.get("calc_answer")
        if answer is not None:
            st.markdown(answer.text)
            if answer.unverified:
                st.warning(
                    "These numbers in the answer could not be traced to your question "
                    "or to a PETROAI calculation; treat them with caution: "
                    + ", ".join(f"{v:g}" for v in answer.unverified),
                    icon=":material/report:",
                )
            elif answer.calls:
                st.success(
                    "Every number in the answer traces to your question or a "
                    "validated calculation.",
                    icon=":material/verified:",
                )
            for i, call in enumerate(answer.calls, start=1):
                with st.expander(f"Calculation {i}: {call.name}", expanded=False):
                    if call.result is not None:
                        result_card(call.result, f"ask_{i}")
                    else:
                        st.error(f"The tool rejected the inputs: {call.error}")

st.divider()
safety_notice(compact=True)
