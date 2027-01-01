"""Session-state defaults shared by all pages."""

from __future__ import annotations

import streamlit as st

DEFAULTS: dict[str, object] = {
    "active_dataset_id": None,  # set in Phase 5
    "chat_history": [],  # used in Phase 4
    "unit_system": "Field",  # "Field" or "SI"
}


def init_state() -> None:
    """Create any missing session-state keys without overwriting existing ones."""
    for key, value in DEFAULTS.items():
        if key not in st.session_state:
            st.session_state[key] = value.copy() if isinstance(value, list) else value
