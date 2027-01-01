"""Phase 9 tests: production data preparation, events, decline study, service and AI context."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from petroai.ai.client import ClaudeClient
from petroai.analytics.production_analysis import (
    ProductionDataError,
    detect_events,
    prepare,
    water_cut_trend,
    well_summary,
)
from petroai.config.settings import Settings, get_settings
from petroai.data.column_mapper import map_columns
from petroai.data.samples import synthetic_production
from petroai.services.dataset_service import DatasetService
from petroai.services.production_service import ProductionService
from tests.unit.test_assistant import FakeMessages


@pytest.fixture(scope="module")
def pdata():  # type: ignore[no-untyped-def]
    df = synthetic_production()
    return prepare(df, map_columns(df))


def test_columns_units_and_derived(pdata) -> None:  # type: ignore[no-untyped-def]
    assert pdata.wells == ["A-1", "A-2", "A-3"]
    assert pdata.units["oil"] == "STB/d" and pdata.units["gor"] == "scf/STB"
    row = pdata.data.iloc[0]
    assert row["gor"] == pytest.approx(1000 * row["gas"] / row["oil"])
    wc = pdata.data["water_cut"].dropna()
    assert ((wc >= 0) & (wc <= 1)).all()


def test_cumulative_uses_record_spacing() -> None:
    df = pd.DataFrame(
        {"Date": ["2024-01-01", "2024-01-11", "2024-01-21"], "Oil (STB/d)": [100.0, 100.0, 100.0]}
    )
    p = prepare(df, map_columns(df))
    # 10-day spacing: 100 x 10 per record
    assert p.data["cum_oil"].tolist() == [1000.0, 2000.0, 3000.0]
    assert any("No well column" in n for n in p.notes)


def test_requires_date_and_oil() -> None:
    df = pd.DataFrame({"RoPen": [1.0, 2.0], "WoBit": [3.0, 4.0]})
    with pytest.raises(ProductionDataError):
        prepare(df, map_columns(df))


def test_planted_events_detected(pdata) -> None:  # type: ignore[no-untyped-def]
    found = {(e.well, e.kind, e.date.strftime("%Y-%m")) for e in detect_events(pdata)}
    assert ("A-1", "water_breakthrough", "2021-01") in found  # month 24
    assert ("A-1", "shut_in", "2022-05") in found  # months 40-41
    assert ("A-2", "rate_rise", "2022-05") in found  # workover month 40
    assert any(w == "A-1" and k == "gor_rise" for w, k, _ in found)
    assert not any(k == "rate_drop" for _, k, _ in found)  # noise is not a "drop"


def test_water_cut_trend(pdata) -> None:  # type: ignore[no-untyped-def]
    assert water_cut_trend(pdata, "A-3") == pytest.approx(0.144, abs=0.02)
    assert abs(water_cut_trend(pdata, "A-1") or 0) < 0.01  # capped at 60 %


def test_well_summary(pdata) -> None:  # type: ignore[no-untyped-def]
    summary = well_summary(pdata).set_index("Well")
    assert summary.loc["A-3", "First date"].isoformat() == "2020-06-01"
    assert summary.loc["A-1", "Latest water cut"] == pytest.approx(0.6, abs=0.01)


def test_volve_style_columns_are_recognised() -> None:
    df = pd.DataFrame(
        {
            "DATEPRD": ["2014-04-01", "2014-04-02"],
            "NPD_WELL_BORE_NAME": ["15/9-F-12", "15/9-F-12"],
            "BORE_OIL_VOL": [3000.0, 2950.0],
            "BORE_GAS_VOL": [450_000.0, 440_000.0],
            "BORE_WAT_VOL": [10.0, 12.0],
            "ON_STREAM_HRS": [24, 24],
        }
    )
    p = prepare(df, map_columns(df))
    assert p.wells == ["15/9-F-12"]
    assert p.units["oil"] == "Sm3/d" and p.units["gor"] == "Sm3/Sm3"
    assert p.data["gor"].iloc[0] == pytest.approx(150.0)


def test_decline_study_and_forecast(pdata) -> None:  # type: ignore[no-untyped-def]
    study = ProductionService.decline(pdata, "A-1", model="hyperbolic")
    assert study.start.strftime("%Y-%m") == "2019-01"  # from the peak by default
    assert (study.rates > 0).all()  # shut-in months excluded
    assert 0.4 < study.fit.b < 0.8  # planted b = 0.6
    dates, rates = ProductionService.forecast(study, years=5)
    assert dates[-1] > study.dates.iloc[-1] and np.all(np.diff(rates) <= 0)


def test_service_loads_synthetic_and_explains() -> None:
    svc = ProductionService(DatasetService(get_settings()))
    info = svc.load_synthetic_example()
    assert "SYNTHETIC" in info.original_filename
    p = svc.prepare(info.id)
    events = svc.events(p)
    ctx = svc.context(p, info.original_filename, events)
    assert "SYNTHETIC example" in ctx
    assert "A-2" in ctx and "Detected events" in ctx
    fake = FakeMessages(chunks=["ok"])
    client = ClaudeClient(
        Settings(_env_file=None, ANTHROPIC_API_KEY="sk-ant-x"), SimpleNamespace(messages=fake)
    )
    assert "".join(svc.explain(client, ctx)) == "ok"
    assert "interpret a production analysis" in fake.calls[0]["system"]
