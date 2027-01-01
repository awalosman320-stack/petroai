"""Password screen shown before the app when PETROAI_APP_PASSWORD is set."""

from __future__ import annotations

import streamlit as st

from petroai.config.access import AttemptTracker
from petroai.config.settings import Settings

_UNLOCKED = "access_unlocked"
_TRACKER = "access_tracker"


def require_access(settings: Settings) -> None:
    """Stop the page here until the right password is entered.

    Does nothing when no password is configured (e.g. on your own computer).
    """
    if not settings.has_app_password or st.session_state.get(_UNLOCKED):
        return

    tracker: AttemptTracker = st.session_state.setdefault(_TRACKER, AttemptTracker())
    expected = settings.app_password.get_secret_value()  # type: ignore[union-attr]

    _, middle, _ = st.columns([1, 2, 1])
    with middle:
        st.markdown("## :material/oil_barrel: PETROAI")
        st.caption("Petroleum Engineering AI Assistant")
        with st.form("access_form"):
            given = st.text_input("Access password", type="password")
            submitted = st.form_submit_button("Open PETROAI", type="primary")
        if tracker.is_locked():
            st.error(f"Too many wrong tries. Wait {tracker.seconds_left():.0f} seconds.")
        elif submitted:
            if tracker.check(given, expected):
                st.session_state[_UNLOCKED] = True
                st.rerun()
            elif tracker.is_locked():
                st.error(f"Too many wrong tries. Wait {tracker.seconds_left():.0f} seconds.")
            else:
                st.error("Wrong password.")
        st.caption("Ask the app owner for access.")
    st.stop()


def lock_button(settings: Settings) -> None:
    """Sidebar button to lock the app again (only when a password is set)."""
    if settings.has_app_password and st.session_state.get(_UNLOCKED):
        if st.sidebar.button("Lock app", icon=":material/lock:"):
            st.session_state[_UNLOCKED] = False
            st.rerun()
