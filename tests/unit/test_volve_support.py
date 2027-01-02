"""Real-rig (Volve / WITSML) data support: mnemonics, SI units, null codes, pit volume."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from petroai.analytics.drilling_analysis import Thresholds, analyse
from petroai.data.column_mapper import map_columns
from petroai.data.quality import build_report
from petroai.units.conversions import conversion_factor, normalise_unit


def _volve_frame(n: int = 200) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        {
            "DEPTH (m)": 3000 + np.arange(n) * 1.0,
            "ROP5 (m/h)": rng.uniform(5, 30, n),  # look-alike listed before the real ROP
            "ROP (m/h)": rng.uniform(10, 20, n),
            "SPPA (kPa)": np.full(n, 20_000.0),
            "TFLO (L/min)": np.full(n, 2_200.0),
            "MFOP (%)": np.full(n, 40.0),
            "TVA (m3)": np.full(n, 70.0),
            "MWTI (g/cm3)": np.full(n, 1.44),
            "MDOA (g/cm3)": np.full(n, 1.42),
            "SWOB (kkgf)": np.full(n, 5.0),
            "HKLD (kkgf)": np.full(n, 130.0),
            "TQA (kN.m)": np.full(n, 20.0),
            "RPM (rpm)": np.full(n, 140.0),
        }
    )


def test_unit_spellings_from_logs_convert() -> None:
    assert normalise_unit("kN.m") == "kN*m"
    assert conversion_factor("kPa", "psi") == pytest.approx(0.145038, rel=1e-5)
    assert conversion_factor("m3", "bbl") == pytest.approx(6.28981, rel=1e-5)  # oil barrel
    assert conversion_factor("kkgf", "lbf") == pytest.approx(2204.62, rel=1e-5)
    assert conversion_factor("m/h", "ft/hr") == pytest.approx(3.28084, rel=1e-5)
    assert conversion_factor("kN.m", "ft*lbf") == pytest.approx(737.562, rel=1e-5)
    assert conversion_factor("unitless", "psi") is None


def test_volve_mnemonics_map_and_exact_match_beats_fuzzy() -> None:
    m = {x.original: x.canonical for x in map_columns(_volve_frame())}
    assert m["ROP (m/h)"] == "rop"
    assert m["ROP5 (m/h)"] is None  # fuzzy look-alike does not take the exact column's slot
    assert m["SPPA (kPa)"] == "spp"
    assert m["TFLO (L/min)"] == "flow_in"
    assert m["MFOP (%)"] == "flow_out_pct"
    assert m["TVA (m3)"] == "pit_volume"
    assert m["MWTI (g/cm3)"] == "mud_density"
    assert m["MDOA (g/cm3)"] == "mud_density_out"
    assert m["SWOB (kkgf)"] == "wob" and m["HKLD (kkgf)"] == "hook_load"
    assert m["TQA (kN.m)"] == "torque"


def test_analysis_converts_to_field_units_without_touching_the_upload() -> None:
    df = _volve_frame()
    original = df.copy()
    a = analyse(df, map_columns(df))
    pd.testing.assert_frame_equal(df, original)  # never silently modified
    assert a.units["spp"] == "psi"
    assert a.data["spp"].iloc[0] == pytest.approx(20_000 * 0.145038, rel=1e-5)
    assert a.data["measured_depth"].iloc[0] == pytest.approx(3000 * 3.28084, rel=1e-5)
    assert a.data["pit_volume"].iloc[0] == pytest.approx(70 * 6.28981, rel=1e-5)
    assert a.data["mud_density"].iloc[0] == pytest.approx(1.44 * 8.3454, rel=1e-3)
    assert any("kPa to psi" in n for n in a.notes)


def test_null_codes_and_impossible_values_become_missing_and_are_reported() -> None:
    df = _volve_frame()
    df.loc[10, "SPPA (kPa)"] = -999.25
    df.loc[11, "TFLO (L/min)"] = -50_205.0  # impossible negative flow
    matches = map_columns(df)
    report = build_report(df, matches)
    codes = {i.code for i in report.issues}
    assert "null_codes" in codes and "range" in codes
    a = analyse(df, matches)
    assert np.isnan(a.data.loc[10, "spp"]) and np.isnan(a.data.loc[11, "flow_in"])
    assert df.loc[10, "SPPA (kPa)"] == -999.25  # upload unchanged


def test_pit_volume_drives_pit_indicator_when_no_gain_column() -> None:
    df = _volve_frame()
    df.loc[120:, "TVA (m3)"] = 75.0  # +5 m3 = +31 bbl and stays
    a = analyse(df, map_columns(df), Thresholds(baseline_rows=20))
    caps = {c.name: c.available for c in a.capabilities}
    assert caps["Pit gain"]
    gains = [e for e in a.events if e.kind == "pit_gain"]
    assert gains and gains[0].start_row == 120
    assert gains[0].peak == pytest.approx(5 * 6.28981, rel=1e-3)


def test_paddle_rise_flags_only_when_pumps_are_steady() -> None:
    df = _volve_frame()
    df.loc[120:, "MFOP (%)"] = 55.0  # return flow up, pumps steady -> indicator
    a = analyse(df, map_columns(df), Thresholds(baseline_rows=20))
    assert any(e.kind == "flow_excess" and e.start_row == 120 for e in a.events)

    df2 = _volve_frame()
    df2.loc[120:, "MFOP (%)"] = 55.0
    df2.loc[120:, "TFLO (L/min)"] = 2_800.0  # pumps increased: paddle rise is expected
    b = analyse(df2, map_columns(df2), Thresholds(baseline_rows=20))
    assert not any(e.kind == "flow_excess" for e in b.events)


def test_rows_without_drilling_measurements_are_skipped_and_noted() -> None:
    df = _volve_frame()
    lwd_only = pd.DataFrame({"DEPTH (m)": 3000.5 + np.arange(50)})
    both = pd.concat([df, lwd_only], ignore_index=True).sort_values("DEPTH (m)", ignore_index=True)
    a = analyse(both, map_columns(both))
    assert any("50 rows have no drilling measurements" in n for n in a.notes)
