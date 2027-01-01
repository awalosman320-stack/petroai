"""PETROAI entry point.

Run from the project folder:
    run_petroai.bat          (Windows, this computer only)
    ./run_petroai.sh         (macOS/Linux, this computer only)
On Streamlit Community Cloud, set the main file path to app/Home.py.
"""

from __future__ import annotations

from collections import defaultdict

import streamlit as st

from components.access import lock_button, require_access
from components.sidebar import sidebar_footer
from page_registry import ALL_PAGES, HOME
from petroai.config.logging_config import setup_logging
from petroai.config.settings import get_settings
from state import init_state

st.set_page_config(
    page_title="PETROAI",
    page_icon=":material/oil_barrel:",
    layout="wide",
    initial_sidebar_state="expanded",
)

settings = get_settings()
settings.ensure_directories()
setup_logging(settings.log_dir, settings.log_level)
require_access(settings)  # password screen when PETROAI_APP_PASSWORD is set
init_state()

# Register pages; the menu itself is drawn below so the title sits above it.
pages: dict[str, st.Page] = {
    info.key: st.Page(info.path, title=info.title, icon=info.icon, default=(info is HOME))
    for info in ALL_PAGES
}
navigation = st.navigation(list(pages.values()), position="hidden")

sections: dict[str, list[str]] = defaultdict(list)
for info in ALL_PAGES:
    sections[info.section].append(info.key)

with st.sidebar:
    st.markdown("## :material/oil_barrel: PETROAI")
    st.caption("Petroleum Engineering AI Assistant")
    for section, keys in sections.items():
        st.caption(f"**{section.upper()}**")
        for key in keys:
            st.page_link(pages[key])

sidebar_footer()
lock_button(settings)
navigation.run()
