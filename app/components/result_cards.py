"""Render a CalculationResult: equation, inputs, steps, answer, assumptions, reference."""

from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from petroai.ai.client import ChatMessage, ClaudeClient
from petroai.ai.errors import AssistantError
from petroai.ai.prompts_loader import load_prompt
from petroai.config.settings import get_settings
from petroai.engineering.results import CalculationResult


def _fmt(value: float) -> str:
    if value == 0:
        return "0"
    magnitude = abs(value)
    if magnitude >= 1e5 or magnitude < 1e-3:
        return f"{value:.4e}"
    if magnitude >= 100:
        return f"{value:,.1f}"
    return f"{value:.4g}"


def result_card(result: CalculationResult, key: str) -> None:
    with st.container(border=True):
        st.markdown(f"#### {result.name}")
        st.latex(result.equation_latex)
        col_in, col_out = st.columns([3, 2])
        with col_in:
            st.caption("Inputs")
            st.dataframe(
                pd.DataFrame(
                    [
                        {"Symbol": sym, "Quantity": q.label, "Value": _fmt(q.value), "Unit": q.unit}
                        for sym, q in result.inputs.items()
                    ]
                ),
                hide_index=True,
                width="stretch",
            )
        with col_out:
            st.metric(result.name, f"{_fmt(result.value)} {result.unit}")
            for q in result.extra.values():
                if q.label and q.unit != "-":
                    st.caption(f"{q.label}: **{_fmt(q.value)} {q.unit}**")
        with st.expander("Calculation steps", expanded=True):
            for i, step in enumerate(result.steps, start=1):
                st.markdown(f"{i}. `{step}`")
        if result.assumptions:
            st.caption("**Assumptions and limits:** " + " · ".join(result.assumptions))
        if result.reference:
            st.caption(f"**Reference:** {result.reference}")
        c1, c2 = st.columns(2)
        with c1:
            _report_button(result, key)
        with c2:
            _explain_button(result, key)


def _report_button(result: CalculationResult, key: str) -> None:
    items: list[CalculationResult] = st.session_state.setdefault("report_items", [])
    if result in items:
        st.caption(":material/check: In report")
    elif st.button("Add to report", key=f"report_{key}", icon=":material/note_add:"):
        items.append(result)
        st.toast(f"Added '{result.name}' to the report")
        st.rerun()


def _explain_button(result: CalculationResult, key: str) -> None:
    settings = get_settings()
    if not settings.has_api_key:
        return
    if st.button("Explain this result", key=f"explain_{key}", icon=":material/psychology:"):
        try:
            client = ClaudeClient(settings)
            payload = json.dumps(result.to_dict(), indent=1, default=str)
            system = load_prompt() + "\n\n" + load_prompt("calculation_explanation_v1")
            st.write_stream(
                client.stream(
                    [ChatMessage("user", "Explain this calculation:\n\n" + payload)], system
                )
            )
        except AssistantError as exc:
            st.error(exc.user_message)
