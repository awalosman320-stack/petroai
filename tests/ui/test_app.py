"""Phase 3 tests: the dashboard and every page render without errors."""

from __future__ import annotations

from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from page_registry import ALL_PAGES, get_module

APP_DIR = Path(__file__).resolve().parents[2] / "app"
TIMEOUT = 30


def test_registry_keys_and_paths_are_valid() -> None:
    keys = [info.key for info in ALL_PAGES]
    assert len(keys) == len(set(keys)), "Duplicate page keys"
    for info in ALL_PAGES:
        assert (APP_DIR / info.path).is_file(), f"Missing page file: {info.path}"
        assert info.icon.startswith(":material/")


def test_get_module_unknown_key_raises() -> None:
    with pytest.raises(KeyError):
        get_module("does-not-exist")


def test_home_loads_dashboard_by_default() -> None:
    at = AppTest.from_file(str(APP_DIR / "Home.py"), default_timeout=TIMEOUT).run()
    assert not at.exception
    assert at.title[0].value == "PETROAI"
    assert at.warning, "Safety notice missing from dashboard"


def test_sidebar_unit_selector_defaults_to_field() -> None:
    at = AppTest.from_file(str(APP_DIR / "Home.py"), default_timeout=TIMEOUT).run()
    assert at.sidebar.radio[0].value == "Field"


def test_assistant_page_renders_without_calling_claude() -> None:
    at = AppTest.from_file(str(APP_DIR / "Home.py"), default_timeout=TIMEOUT).run()
    at.switch_page("pages/assistant.py").run()
    assert not at.exception
    assert at.title[0].value == "AI Assistant"
    # Either the chat box (key set) or a clear missing-key error (no key).
    assert at.chat_input or at.error


@pytest.mark.slow
def test_assistant_chat_round_trip_with_fake_claude(monkeypatch: pytest.MonkeyPatch) -> None:
    import petroai.ai.client as client_module
    from petroai.config.settings import get_settings
    from tests.unit.test_assistant import FakeMessages

    fake = FakeMessages(chunks=["Skin is ", "extra pressure drop near the wellbore."])
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test-key")
    monkeypatch.setattr(
        client_module.anthropic, "Anthropic", lambda **kwargs: type("C", (), {"messages": fake})()
    )
    get_settings.cache_clear()
    st.cache_resource.clear()  # drop any real client cached by earlier tests
    try:
        at = AppTest.from_file(str(APP_DIR / "Home.py"), default_timeout=TIMEOUT).run()
        at.switch_page("pages/assistant.py").run()
        at.chat_input[0].set_value("What is skin?").run()
        assert not at.exception
        assert not at.error
        history = at.session_state["chat_history"]
        assert [m.role for m in history] == ["user", "assistant"]
        assert history[1].content == "Skin is extra pressure drop near the wellbore."
        assert fake.calls[0]["messages"][-1]["content"] == "What is skin?"
    finally:
        get_settings.cache_clear()
        st.cache_resource.clear()


def test_data_upload_page_empty_state() -> None:
    at = AppTest.from_file(str(APP_DIR / "Home.py"), default_timeout=TIMEOUT).run()
    at.switch_page("pages/data_upload.py").run()
    assert not at.exception
    assert any("No datasets yet" in box.value for box in at.info)


def test_data_upload_page_shows_report_for_stored_dataset() -> None:
    from petroai.config.settings import get_settings
    from petroai.services.dataset_service import DatasetService
    from tests.unit.test_data_pipeline import csv_bytes, drilling_frame

    DatasetService(get_settings()).ingest(csv_bytes(drilling_frame()), "Kick_Detection.csv")
    at = AppTest.from_file(str(APP_DIR / "Home.py"), default_timeout=TIMEOUT).run()
    at.switch_page("pages/data_upload.py").run()
    assert not at.exception
    assert at.metric[0].value == "303"
    assert any("duplicate rows" in w.value for w in at.warning)
    assert any("start-up" in w.value for w in at.warning)


def test_drilling_page_without_data_points_to_upload() -> None:
    at = AppTest.from_file(str(APP_DIR / "Home.py"), default_timeout=TIMEOUT).run()
    at.switch_page("pages/drilling.py").run()
    assert not at.exception
    assert any("Data Upload" in box.value for box in at.info)


@pytest.mark.slow
def test_drilling_page_shows_influx_alert() -> None:
    from petroai.config.settings import get_settings
    from petroai.services.dataset_service import DatasetService
    from tests.unit.test_drilling_analysis import kick_frame

    DatasetService(get_settings()).ingest(kick_frame().to_csv(index=False).encode(), "k.csv")
    at = AppTest.from_file(str(APP_DIR / "Home.py"), default_timeout=TIMEOUT).run()
    at.switch_page("pages/drilling.py").run()
    assert not at.exception
    assert any("Possible influx pattern" in e.value for e in at.error)
    assert at.dataframe, "events table missing"


@pytest.mark.slow
def test_pressure_page_tabs_render_and_block_classification() -> None:
    from petroai.config.settings import get_settings
    from petroai.services.dataset_service import DatasetService
    from tests.unit.test_drilling_analysis import kick_frame

    DatasetService(get_settings()).ingest(kick_frame().to_csv(index=False).encode(), "k.csv")
    at = AppTest.from_file(str(APP_DIR / "Home.py"), default_timeout=60).run()
    at.switch_page("pages/formation_pressure.py").run()
    assert not at.exception
    assert any("blocked" in e.value for e in at.error)
    train = next(b for b in at.button if b.label == "Train and evaluate")
    train.click().run(timeout=120)
    assert not at.exception
    assert any("Random vs honest split" in x.value for x in [*at.error, *at.warning, *at.success])


def test_reservoir_page_all_tabs_compute_without_errors() -> None:
    at = AppTest.from_file(str(APP_DIR / "Home.py"), default_timeout=TIMEOUT).run()
    at.switch_page("pages/reservoir.py").run()
    assert not at.exception
    assert not at.error, [e.value for e in at.error]
    metrics = {m.label: m.value for m in at.metric}
    assert "Original oil in place, N" in metrics
    assert metrics["Original oil in place, N"].startswith("10,0") or metrics[
        "Original oil in place, N"
    ].startswith("9,9")
    assert at.latex, "equations not rendered"


def test_reservoir_invalid_input_shows_message_not_crash() -> None:
    at = AppTest.from_file(str(APP_DIR / "Home.py"), default_timeout=TIMEOUT).run()
    at.switch_page("pages/reservoir.py").run()
    at.radio(key="flow_calc").set_value("Radial inflow (steady state)").run()
    pwf = next(n for n in at.number_input if n.label == "pwf (psi)")
    pwf.set_value(5000.0).run()
    assert not at.exception
    assert any("Invalid input" in e.value for e in at.error)


def test_production_page_ipr_works_without_data() -> None:
    at = AppTest.from_file(str(APP_DIR / "Home.py"), default_timeout=TIMEOUT).run()
    at.switch_page("pages/production.py").run()
    assert not at.exception
    assert any("Maximum oil rate" in m.label for m in at.metric)


@pytest.mark.slow
def test_production_page_with_synthetic_example() -> None:
    at = AppTest.from_file(str(APP_DIR / "Home.py"), default_timeout=60).run()
    at.switch_page("pages/production.py").run()
    next(b for b in at.button if b.label == "Load synthetic example").click().run()
    assert not at.exception
    assert any("SYNTHETIC" in w.value for w in at.warning)
    labels = [m.label for m in at.metric]
    assert "b exponent" in labels and "Hindcast error (MAPE)" in labels
    assert any(m.label.startswith("Estimated ultimate recovery") for m in at.metric)


def test_calculator_field_and_si_agree() -> None:
    at = AppTest.from_file(str(APP_DIR / "Home.py"), default_timeout=TIMEOUT).run()
    at.switch_page("pages/calculator.py").run()
    assert not at.exception and not at.error
    at.text_input[0].set_value("hydrostatic").run()
    field_value = next(m.value for m in at.metric if m.label == "Hydrostatic pressure")
    assert field_value.startswith("5,200")
    at.session_state["unit_system"] = "SI"  # what the sidebar radio sets
    at.run()
    assert not at.exception
    assert any("35,852.7 kPa" in s.value for s in at.success)


def test_unit_converter_oil_barrel() -> None:
    at = AppTest.from_file(str(APP_DIR / "Home.py"), default_timeout=TIMEOUT).run()
    at.switch_page("pages/calculator.py").run()
    quantity = next(s for s in at.selectbox if s.label == "Quantity")
    quantity.set_value("Liquid rate").run()
    metric = next(m for m in at.metric if "STB/d" in m.label)
    assert metric.value.startswith("0.158987")


def test_ask_tab_uses_tools_with_fake_claude(monkeypatch: pytest.MonkeyPatch) -> None:
    import petroai.ai.client as client_module
    from petroai.config.settings import get_settings
    from tests.unit.test_calculator import ToolFake

    fake = ToolFake("Hydrostatic pressure is 6,370 psi.")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test-key")
    monkeypatch.setattr(
        client_module.anthropic, "Anthropic", lambda **kw: type("C", (), {"messages": fake})()
    )
    get_settings.cache_clear()
    at = AppTest.from_file(str(APP_DIR / "Home.py"), default_timeout=TIMEOUT).run()
    at.switch_page("pages/calculator.py").run()
    at.text_area[0].set_value("Hydrostatic at 9800 ft with 12.5 ppg?").run()
    next(b for b in at.button if b.label == "Calculate and explain").click().run()
    assert not at.exception
    assert any("6,370 psi" in m.value for m in at.markdown)
    assert any("traces to your question" in s.value for s in at.success)


def test_reports_page_builds_downloadable_report() -> None:
    at = AppTest.from_file(str(APP_DIR / "Home.py"), default_timeout=TIMEOUT).run()
    at.switch_page("pages/reservoir.py").run()
    next(b for b in at.button if b.label == "Add to report").click().run()
    at.switch_page("pages/reports.py").run()
    assert not at.exception
    assert any(d.label.startswith("Download") for d in at.get("download_button"))
    assert any(c.label.startswith("Porosity") for c in at.checkbox)


def test_password_screen_blocks_until_right_password(monkeypatch: pytest.MonkeyPatch) -> None:
    from petroai.config.settings import get_settings

    monkeypatch.setenv("PETROAI_APP_PASSWORD", "Reservoir-2027!")
    get_settings.cache_clear()
    try:
        at = AppTest.from_file(str(APP_DIR / "Home.py"), default_timeout=TIMEOUT).run()
        assert not at.exception
        assert not at.title, "Dashboard must not show before the password"
        at.text_input[0].input("wrong")
        at.button[0].click().run()
        assert at.error[0].value == "Wrong password."
        assert not at.title
        at.text_input[0].input("Reservoir-2027!")
        at.button[0].click().run()
        assert not at.exception
        assert at.title[0].value == "PETROAI"
        assert any(b.label == "Lock app" for b in at.sidebar.button)
    finally:
        monkeypatch.delenv("PETROAI_APP_PASSWORD")
        get_settings.cache_clear()
