"""Data Upload page: ingest, identify columns, check quality, clean into new versions."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from components.disclaimers import safety_notice
from components.layout import page_header
from page_registry import get_module
from petroai.data.column_mapper import matches_to_frame
from petroai.data.loaders import DataLoadError, excel_sheets
from petroai.data.transforms import propose_steps
from petroai.services.dataset_service import DatasetInfo
from services_cache import dataset_service

SEVERITY_ICON = {
    "error": ":material/error:",
    "warning": ":material/warning:",
    "info": ":material/info:",
}

page_header(get_module("data"))
service = dataset_service()

# --- Upload -----------------------------------------------------------------------
with st.expander(
    "Upload a new dataset", expanded=not service.list_datasets(), icon=":material/upload:"
):
    uploaded = st.file_uploader("CSV or Excel file", type=["csv", "txt", "xlsx", "xls"])
    sheet = None
    if uploaded is not None and uploaded.name.lower().endswith((".xlsx", ".xls")):
        try:
            sheet = st.selectbox("Sheet", excel_sheets(uploaded.getvalue()))
        except Exception as exc:  # unreadable workbook
            st.error(f"Could not read the workbook: {exc}")
    if uploaded is not None and st.button("Add dataset", type="primary"):
        try:
            info = service.ingest(uploaded.getvalue(), uploaded.name, sheet)
        except DataLoadError as exc:
            st.error(str(exc))
        else:
            st.session_state["active_dataset_id"] = info.id
            st.success(
                f"Stored **{info.original_filename}** (dataset #{info.id}). "
                "The original file is kept unchanged."
            )

datasets = service.list_datasets()
if not datasets:
    st.info("No datasets yet. Upload a CSV or Excel file to begin.", icon=":material/info:")
    st.stop()

# --- Dataset and version selection ------------------------------------------------
ids = [d.id for d in datasets]
active = st.session_state.get("active_dataset_id")
index = ids.index(active) if active in ids else 0
col_a, col_b = st.columns([3, 1])
chosen: DatasetInfo = col_a.selectbox(
    "Dataset",
    datasets,
    index=index,
    format_func=lambda d: f"#{d.id}  {d.original_filename}  ({d.versions[0].n_rows:,} rows)",
)
st.session_state["active_dataset_id"] = chosen.id
versions = sorted(v.version for v in chosen.versions)
version = col_b.selectbox(
    "Version",
    versions,
    index=len(versions) - 1,
    format_func=lambda v: "v0 (original)" if v == 0 else f"v{v} (cleaned)",
)

profile = service.profile(chosen.id, version)
frame, report = profile.frame, profile.report

c1, c2, c3, c4 = st.columns(4)
c1.metric("Rows", f"{report.n_rows:,}")
c2.metric("Columns", report.n_columns)
c3.metric("Recognised columns", sum(1 for m in profile.matches if m.canonical))
c4.metric("Issues (errors / warnings)", f"{report.counts['error']} / {report.counts['warning']}")

tab_preview, tab_columns, tab_quality, tab_clean, tab_history = st.tabs(
    ["Preview", "Columns & units", "Quality report", "Cleaning", "Versions"]
)

with tab_preview:
    st.dataframe(frame.head(200), width="stretch", height=360)
    st.caption(f"First {min(200, len(frame))} of {len(frame):,} rows. Values shown as stored.")
    with st.expander("Summary statistics"):
        st.dataframe(frame.describe().T, width="stretch")

with tab_columns:
    st.dataframe(matches_to_frame(profile.matches), width="stretch", hide_index=True)
    st.caption(
        "**assumed default** = the file does not state the unit; PETROAI uses the usual "
        "field unit until you confirm it. **unknown** = no safe assumption exists, so "
        "the column is excluded from unit-dependent calculations."
    )

with tab_quality:
    if not report.issues:
        st.success("No issues found.")
    for issue in sorted(
        report.issues, key=lambda i: ("error", "warning", "info").index(i.severity)
    ):
        text = issue.message
        if issue.rows:
            shown = ", ".join(map(str, issue.rows[:10]))
            text += f"  \nRows: {shown}{' ...' if len(issue.rows) > 10 else ''}"
        {"error": st.error, "warning": st.warning, "info": st.info}[issue.severity](
            text, icon=SEVERITY_ICON[issue.severity]
        )
    if report.missing:
        st.subheader("Missing values")
        st.dataframe(pd.Series(report.missing, name="missing"), width="stretch")

with tab_clean:
    steps = propose_steps(report)
    if not steps:
        st.success("Nothing to clean in this version.")
    else:
        st.markdown(
            "Select the changes to apply. A **new version** is created; this version "
            "and the original file stay exactly as they are."
        )
        selected = [
            s.code
            for s in steps
            if st.checkbox(
                f"{s.title} - {s.detail}",
                value=s.recommended,
                key=f"step_{chosen.id}_{version}_{s.code}",
            )
        ]
        st.caption(
            "Outliers and level shifts are never removed automatically: in drilling "
            "data they are often the real events, such as a kick."
        )
        if st.button("Create cleaned version", type="primary", disabled=not selected):
            new = service.create_cleaned_version(chosen.id, selected, from_version=version)
            st.success(f"Created v{new.version}: {new.n_rows:,} rows, {new.n_columns} columns.")
            st.rerun()

with tab_history:
    rows = [
        {
            "Version": f"v{v.version}",
            "From": "-" if v.parent_version is None else f"v{v.parent_version}",
            "Rows": v.n_rows,
            "Columns": v.n_columns,
            "Changes": "; ".join(str(t["title"]) for t in v.transforms) or "original upload",
            "Created": v.created_at.strftime("%Y-%m-%d %H:%M"),
            "SHA-256": v.sha256[:16],
        }
        for v in chosen.versions
    ]
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    if st.button("Verify original file is unchanged", icon=":material/verified:"):
        if service.verify_raw(chosen.id):
            st.success("The original file matches its stored SHA-256 fingerprint.")
        else:
            st.error("The original file is missing or has changed since upload.")

st.divider()
safety_notice(compact=True)
