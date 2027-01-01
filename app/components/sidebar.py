"""Sidebar content shown under the navigation menu."""

from __future__ import annotations

import streamlit as st

import petroai
from petroai.config.settings import get_settings


def sidebar_footer() -> None:
    """Unit system selector, system status and version."""
    settings = get_settings()
    with st.sidebar:
        st.divider()
        st.radio(
            "Unit system",
            options=["Field", "SI"],
            key="unit_system",
            horizontal=True,
            help="Used by the calculators and charts from Phase 8 onwards.",
        )
        if settings.has_api_key:
            st.caption(":material/check_circle: Claude API key configured")
        else:
            st.caption(":material/error: Claude API key not set (needed from Phase 4)")
        st.caption(f"PETROAI v{petroai.__version__}")
