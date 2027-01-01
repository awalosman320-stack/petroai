"""Safety and accuracy notices shown across the app."""

from __future__ import annotations

import streamlit as st

SAFETY_TEXT = (
    "PETROAI is an advisory and educational tool. Its analyses and AI interpretations "
    "are not verified operational diagnoses and do not replace approved well-control "
    "procedures or qualified operational personnel."
)


def safety_notice(compact: bool = False) -> None:
    """Show the standard safety notice."""
    if compact:
        st.caption(f":material/warning: {SAFETY_TEXT}")
    else:
        st.warning(SAFETY_TEXT, icon=":material/warning:")
