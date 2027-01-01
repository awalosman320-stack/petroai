"""Shared service instances, created once per app process."""

from __future__ import annotations

import streamlit as st

from petroai.config.settings import get_settings
from petroai.services.dataset_service import DatasetService


@st.cache_resource(show_spinner=False)
def get_dataset_service(database_url: str) -> DatasetService:
    # database_url is the cache key so tests with a temporary database get their own
    return DatasetService(get_settings())


def dataset_service() -> DatasetService:
    return get_dataset_service(get_settings().database_url)
