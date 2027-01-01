"""Shared test setup.

- Makes the app/ folder importable, as `streamlit run` does.
- Points every test at a temporary data folder and database, so tests never
  touch your real data/, models/ or logs/ folders.
"""

from __future__ import annotations

import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

APP_DIR = Path(__file__).resolve().parents[1] / "app"
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))


@pytest.fixture(autouse=True)
def isolated_storage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    import streamlit as st

    from petroai.config.settings import get_settings

    monkeypatch.setenv("PETROAI_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("PETROAI_MODELS_DIR", str(tmp_path / "models"))
    monkeypatch.setenv("PETROAI_LOG_DIR", str(tmp_path / "logs"))
    monkeypatch.setenv("PETROAI_DATABASE_URL", f"sqlite:///{(tmp_path / 'test.db').as_posix()}")
    get_settings.cache_clear()
    st.cache_resource.clear()
    yield tmp_path
    from petroai.storage.db import dispose_all

    get_settings.cache_clear()
    st.cache_resource.clear()
    dispose_all()
