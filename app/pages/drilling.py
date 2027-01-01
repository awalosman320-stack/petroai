"""Drilling Intelligence page."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from components.charts import correlation_figure, depth_figure, tracks_figure
from components.disclaimers import safety_notice
from components.layout import page_header
from page_registry import get_module
from petroai.ai.client import ClaudeClient
from petroai.ai.context_builder import LABELS
from petroai.ai.errors import AssistantError
from petroai.analytics.drilling_analysis import Thresholds, correlation_table
from petroai.config.settings import get_settings
from petroai.services.drilling_service import DrillingService
from services_cache import dataset_service

page_header(get_module("drilling"))
datasets = dataset_service()
drilling = DrillingService(datasets)

available = datasets.list_datasets()
if not available:
    st.info(
        "Upload a drilling dataset on the **Data Upload** page first.",
        icon=":material/upload_file:",
    )
    st.page_link("pages/data_upload.py", label="Go to Data Upload", icon=":material/upload_file:")
    st.stop()

# --- Dataset selection & thresholds -----------------------------------------------
ids = [d.id for d in available]
active = st.session_state.get("active_dataset_id")
col_a, col_b = st.columns([3, 1])
chosen = col_a.selectbox(
    "Dataset",
    available,
    index=ids.index(active) if active in ids else 0,
    format_func=lambda d: f"#{d.id}  {d.original_filename}",
)
st.session_state["active_dataset_id"] = chosen.id
versions = sorted(v.version for v in chosen.versions)
version = col_b.selectbox(
    "Version",
    versions,
    index=len(versions) - 1,
    format_func=lambda v: "v0 (original)" if v == 0 else f"v{v} (cleaned)",
)

with st.expander("Detection settings", icon=":material/tune:"):
    c1, c2, c3 = st.columns(3)
    thresholds = Thresholds(
        baseline_rows=c1.number_input("Baseline window (rows)", 10, 1000, 50, 10),
        min_rows=c2.number_input("Minimum duration (rows)", 1, 500, 5),
        rop_break_ratio=c3.number_input("ROP break ratio (x baseline)", 1.1, 10.0, 2.0, 0.1),
        flow_excess_pct=c1.number_input("Flow-out excess (% points)", 0.5, 100.0, 5.0, 0.5),
        pit_gain_bbl=c2.number_input("Pit gain above baseline", 0.1, 100.0, 1.0, 0.1),
        spp_drop_pct=c3.number_input("SPP drop (% below baseline)", 0.5, 50.0, 5.0, 0.5),
    )

analysis = drilling.analyse(chosen.id, version, thresholds)
data = analysis.data
for note in analysis.notes:
    st.caption(f":material/info: {note}")

# --- Readiness --------------------------------------------------------------------
st.subheader("What this dataset supports")
cols = st.columns(3)
for i, cap in enumerate(analysis.capabilities):
    icon = ":material/check_circle:" if cap.available else ":material/block:"
    cols[i % 3].markdown(
        f"{icon} **{cap.name}**" + ("" if cap.available else f"  \n<small>{cap.reason}</small>"),
        unsafe_allow_html=True,
    )

# --- Alerts & events --------------------------------------------------------------
st.subheader("Indicators")
if not analysis.events:
    st.success(
        "No indicator events detected with the current settings.", icon=":material/check_circle:"
    )
for alert in analysis.alerts:
    where = f"row {alert.start_row}" + (f", {alert.depth:,.2f} ft" if alert.depth else "")
    if alert.level == "attention":
        st.error(
            f"**Possible influx pattern** ({where}): {alert.message}", icon=":material/warning:"
        )
    else:
        st.warning(f"{where}: {alert.message}", icon=":material/visibility:")

if analysis.events:
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Indicator": e.title,
                    "Start row": e.start_row,
                    "End row": e.end_row,
                    "Rows": e.n_rows,
                    "Start depth": None if e.start_depth is None else round(e.start_depth, 2),
                    "End depth": None if e.end_depth is None else round(e.end_depth, 2),
                    "Magnitude": e.peak_label,
                    "Why it matters": e.meaning,
                }
                for e in analysis.events
            ]
        ),
        width="stretch",
        hide_index=True,
    )
    st.caption(
        "Indicators are rule-based patterns, not confirmed events. Each could also "
        "come from sensor, pump or surface-handling changes."
    )

# --- Charts -----------------------------------------------------------------------
st.subheader("Parameter tracks")
plottable = [c for c in data.columns if data[c].nunique() > 1]
preferred = [
    c
    for c in ("rop", "flow_excess_pct", "pit_gain", "spp", "overbalance_psi", "wob")
    if c in plottable
]
tracks = st.multiselect(
    "Tracks",
    plottable,
    default=preferred[:5] or plottable[:4],
    format_func=lambda c: LABELS.get(c, c),
)
axis = st.radio("Horizontal axis", ["Row order (time)", "Depth log"], horizontal=True)
if tracks:
    if axis == "Depth log" and analysis.depth_column:
        st.plotly_chart(
            depth_figure(data, analysis.depth_column, tracks, LABELS, analysis.units),
            width="stretch",
        )
        st.caption(
            "Depth logs are hard to read when depth barely changes, as in short "
            "simulator runs; use row order in that case."
        )
    else:
        events = [(e.kind, e.title, e.start_row, e.end_row) for e in analysis.events]
        onset = next((al.start_row for al in analysis.alerts if al.level == "attention"), None)
        st.plotly_chart(
            tracks_figure(
                data, tracks, LABELS, analysis.units, events, onset, "Possible influx onset"
            ),
            width="stretch",
        )
    unit_notes = [
        f"{LABELS.get(c, c)}: {analysis.unit_sources[c]}"
        for c in tracks
        if analysis.unit_sources.get(c) in ("assumed default", "unknown")
    ]
    if unit_notes:
        st.caption("Units not stated in the file - " + "; ".join(unit_notes))

# --- Relationships ----------------------------------------------------------------
with st.expander("Relationships between parameters", icon=":material/hub:"):
    corr = correlation_table(analysis)
    if corr.shape[0] >= 2:
        st.plotly_chart(correlation_figure(corr, LABELS), width="stretch")
    st.caption(
        "Spearman rank correlation. Correlation is not causation: in drilling data, "
        "parameters often move together because the driller changed them together "
        "or because the formation changed, not because one causes the other."
    )

# --- AI interpretation ------------------------------------------------------------
st.subheader("Engineering interpretation")
settings = get_settings()
simulator = st.checkbox(
    "This dataset is simulator output",
    value="kick" in chosen.original_filename.lower()
    or "formation_pressure" in chosen.original_filename.lower(),
)
if not settings.has_api_key:
    st.info("Add a Claude API key to .env to enable AI interpretation.")
elif st.button("Explain these findings", type="primary", icon=":material/psychology:"):
    try:
        client = ClaudeClient(settings)
        st.write_stream(drilling.explain(client, analysis, chosen.original_filename, simulator))
    except AssistantError as exc:
        st.error(exc.user_message)
    st.caption(
        "AI interpretation of PETROAI's computed results. It is not a verified "
        "operational diagnosis."
    )

st.divider()
safety_notice(compact=True)
