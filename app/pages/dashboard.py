"""Home dashboard: module overview and system status."""

from __future__ import annotations

import streamlit as st

from components.disclaimers import safety_notice
from page_registry import MODULES
from petroai.config.settings import get_settings

CURRENT_PHASE = 12

settings = get_settings()

st.title("PETROAI")
st.markdown(
    "Petroleum engineering analysis for drilling, formation pressure, reservoir and "
    "production data. Validated Python functions perform every calculation; "
    "Claude explains the results."
)

# --- System status -----------------------------------------------------------
col1, col2, col3, col4 = st.columns(4)
ready = sum(1 for m in MODULES if m.phase <= CURRENT_PHASE)
col1.metric("Modules available", f"{ready} / {len(MODULES)}")
col2.metric("Build phase", f"{CURRENT_PHASE} of 12")
col3.metric("Claude API", "Configured" if settings.has_api_key else "Not set")
col4.metric("Unit system", st.session_state.get("unit_system", "Field"))

st.divider()

# --- Module cards ------------------------------------------------------------
st.subheader("Modules")
columns = st.columns(3)
for index, info in enumerate(MODULES):
    with columns[index % 3], st.container(border=True):
        st.markdown(f"**{info.title}**")
        st.caption(info.summary)
        status = "Available" if info.phase <= CURRENT_PHASE else f"Planned: Phase {info.phase}"
        st.caption(f"Status: {status}")
        st.page_link(info.path, label="Open", icon=info.icon)

st.divider()
safety_notice()
