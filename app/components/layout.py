"""Page headers and placeholder layouts."""

from __future__ import annotations

import streamlit as st

from components.disclaimers import safety_notice
from page_registry import ModuleInfo, get_module


def page_header(info: ModuleInfo) -> None:
    """Title and one-line summary for a module page."""
    st.title(info.title)
    st.caption(info.summary)


def placeholder_page(key: str) -> None:
    """Render a module page that is not built yet."""
    info = get_module(key)
    page_header(info)

    st.info(
        f"This module is scheduled for **Phase {info.phase}**. "
        "The page is in place so navigation works end to end.",
        icon=":material/schedule:",
    )

    if info.features:
        st.subheader("Planned capabilities")
        for feature in info.features:
            st.markdown(f"- {feature}")

    st.divider()
    safety_notice(compact=True)
