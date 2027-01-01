"""Phase 6 tests: drilling indicator detection, alerts, AI context and service."""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from petroai.ai.client import ClaudeClient
from petroai.ai.context_builder import drilling_context
from petroai.analytics.drilling_analysis import (
    Thresholds,
    analyse,
    correlation_table,
    detect_excursions,
)
from petroai.config.settings import Settings, get_settings
from petroai.data.column_mapper import map_columns
from petroai.services.dataset_service import DatasetService
from petroai.services.drilling_service import DrillingService
from tests.unit.test_assistant import FakeMessages


def kick_frame(n: int = 1000, kick_at: int = 700, break_at: int = 500) -> pd.DataFrame:
    """Synthetic log: drilling break at row 500, influx from row 700."""
    rng = np.random.default_rng(3)
    rows = np.arange(n)
    flow_in = 0.95 + rng.normal(0, 2e-4, n)
    influx = np.clip((rows - kick_at) / 50, 0, 1) * 0.9
    return pd.DataFrame(
        {
            "WellDepth": np.linspace(12_640, 12_665, n),
            "BTBR": np.linspace(12_640, 12_665, n),
            "RoPen": np.where(rows >= break_at, 160.0, 20.0) + rng.normal(0, 1, n),
            "WoBit": 39_700 + rng.normal(0, 20, n),
            "BSize": np.full(n, 12.25),
            "FDensity": np.full(n, 78.547),
            "FIn": flow_in,
            "FOut": flow_in + influx,
            "DPPress": 1700 - 120 * np.clip((rows - kick_at) / 50, 0, 1) + rng.normal(0, 1, n),
            "ActiveGL": np.cumsum(np.where(rows >= kick_at, 0.08, 0.0)) + rng.normal(0, 0.01, n),
            "FPress": np.where(rows >= 650, 8223.0, 6800.0),
            "WBoPress": 6956 + rng.normal(0, 1, n),
        }
    )


def run(df: pd.DataFrame, **kw: float) -> object:
    return analyse(df, map_columns(df), Thresholds(**kw) if kw else None)  # type: ignore[arg-type]


def test_detects_each_indicator_near_planted_rows() -> None:
    a = run(kick_frame())
    first = {}
    for e in a.events:  # type: ignore[attr-defined]
        first.setdefault(e.kind, e.start_row)
    assert 495 <= first["drilling_break"] <= 510
    assert 700 <= first["flow_excess"] <= 720
    assert 700 <= first["pit_gain"] <= 740
    assert 700 <= first["spp_drop"] <= 740
    assert first["underbalance"] == 650


def test_concurrent_indicators_raise_attention_alert() -> None:
    a = run(kick_frame())
    attention = [al for al in a.alerts if al.level == "attention"]  # type: ignore[attr-defined]
    assert attention and 700 <= attention[0].start_row <= 720
    assert "not" not in attention[0].message.lower() or "verify" in attention[0].message.lower()


def test_quiet_log_has_no_events() -> None:
    df = kick_frame()
    df["RoPen"] = 20 + np.random.default_rng(1).normal(0, 1, len(df))
    df["FOut"] = df["FIn"]
    df["ActiveGL"] = 0.0
    df["DPPress"] = 1700.0
    df["FPress"] = 6800.0
    assert run(df).events == []  # type: ignore[attr-defined]


def test_underbalance_without_influx_is_flagged_as_inconsistent() -> None:
    df = kick_frame()
    df["FOut"], df["ActiveGL"], df["DPPress"] = df["FIn"], 0.0, 1700.0
    df["RoPen"] = 20.0
    messages = [al.message for al in run(df).alerts]  # type: ignore[attr-defined]
    assert any("physically inconsistent" in m for m in messages)


def test_thresholds_change_sensitivity() -> None:
    assert not [
        e
        for e in run(kick_frame(), rop_break_ratio=20.0).events  # type: ignore[attr-defined]
        if e.kind == "drilling_break"
    ]


def test_reference_is_frozen_so_long_events_persist() -> None:
    x = pd.Series([1.0] * 100 + [5.0] * 400)
    events = detect_excursions(x, "rise_abs", 1.0, window=50, min_rows=5)
    assert events == [(100, 499, 4.0)]


def test_missing_rpm_torque_reported_not_faked() -> None:
    a = run(kick_frame())
    caps = {c.name: c for c in a.capabilities}  # type: ignore[attr-defined]
    assert not caps["Mechanical specific energy"].available
    assert "rpm" in caps["d-exponent"].reason
    assert "mse_psi" not in a.data and "d_exponent" not in a.data  # type: ignore[attr-defined]


def test_mse_and_d_exponent_computed_when_data_allows() -> None:
    df = kick_frame(200)
    df["RPM"], df["Torque"] = 120.0, 15_000.0
    a = run(df)
    assert a.data["mse_psi"].notna().all() and a.data["d_exponent"].notna().all()  # type: ignore[attr-defined]


def test_density_converted_and_ecd_derived() -> None:
    a = run(kick_frame(200))
    assert a.units["mud_density"] == "ppg"  # type: ignore[attr-defined]
    assert a.data["mud_density"].iloc[0] == pytest.approx(10.5, abs=0.01)  # type: ignore[attr-defined]
    assert a.data["ecd_ppg"].iloc[0] == pytest.approx(6956 / (0.052 * 12_640), abs=0.01)  # type: ignore[attr-defined]


def test_correlation_table_is_square() -> None:
    corr = correlation_table(run(kick_frame(200)))  # type: ignore[arg-type]
    assert corr.shape[0] == corr.shape[1] >= 5


def test_context_contains_facts_and_limits() -> None:
    text = drilling_context(run(kick_frame()), "synthetic.csv", "simulator")  # type: ignore[arg-type]
    assert "Flow-out exceeds flow-in: rows 7" in text
    assert "NOT run (missing: torque, rpm)" in text
    assert "[unit unknown]" in text  # flow units
    assert "Data source note: simulator" in text


def test_service_explains_with_drilling_prompt() -> None:
    svc = DatasetService(get_settings())
    info = svc.ingest(kick_frame().to_csv(index=False).encode(), "kick.csv")
    drilling = DrillingService(svc)
    analysis = drilling.analyse(info.id)
    fake = FakeMessages(chunks=["Interpretation"])
    client = ClaudeClient(
        Settings(_env_file=None, ANTHROPIC_API_KEY="sk-ant-x"), SimpleNamespace(messages=fake)
    )
    assert "".join(drilling.explain(client, analysis, "kick.csv", simulator=True)) == (
        "Interpretation"
    )
    call = fake.calls[0]
    assert "interpret a drilling data analysis" in call["system"]
    assert "Indicator events" in call["messages"][0]["content"]


DATADRILL_DIR = Path(os.environ.get("PETROAI_DATADRILL_DIR", "tests/fixtures/datadrill"))


@pytest.mark.skipif(
    not (DATADRILL_DIR / "Kick_Detection.csv").is_file(), reason="DataDRILL files not present"
)
def test_real_kick_detected_at_published_depth() -> None:
    df = pd.read_csv(DATADRILL_DIR / "Kick_Detection.csv").iloc[1:].drop_duplicates()
    a = run(df.reset_index(drop=True))
    attention = [al for al in a.alerts if al.level == "attention"]  # type: ignore[attr-defined]
    assert attention
    assert attention[0].depth == pytest.approx(12_650, abs=1)  # paper: kick at 12,650 ft


@pytest.mark.skipif(
    not (DATADRILL_DIR / "Formation_Pressure_Prediction.csv").is_file(),
    reason="DataDRILL files not present",
)
def test_real_pressure_file_has_no_influx_alert() -> None:
    df = pd.read_csv(DATADRILL_DIR / "Formation_Pressure_Prediction.csv").iloc[1:]
    a = run(df.reset_index(drop=True))
    assert not [al for al in a.alerts if al.level == "attention"]  # type: ignore[attr-defined]
    assert {e.kind for e in a.events} == {"underbalance"}  # type: ignore[attr-defined]
