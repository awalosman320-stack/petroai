"""Phase 5 tests: loading, column identification, quality report, cleaning, versioning."""

from __future__ import annotations

import io
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from petroai.config.settings import get_settings
from petroai.data.column_mapper import map_columns, match_column
from petroai.data.loaders import DataLoadError, load_table
from petroai.data.quality import build_report
from petroai.data.transforms import apply_steps, propose_steps
from petroai.services.dataset_service import DatasetService


def drilling_frame(n: int = 300) -> pd.DataFrame:
    """Synthetic DataDRILL-like log with known, planted issues."""
    rng = np.random.default_rng(7)
    depth = np.linspace(12_640.0, 12_665.0, n)
    flow_in = 0.953 + rng.normal(0, 1e-4, n)
    flow_out = flow_in + np.where(np.arange(n) > 0.7 * n, 1.5, 0.0) + rng.normal(0, 1e-4, n)
    df = pd.DataFrame(
        {
            "FDensity": np.full(n, 78.547),
            "BDepth": depth,
            "BSize": np.full(n, 12.25),
            "MVis": np.full(n, 10.0),
            "FPress": np.where(depth < 12_650, 7262.0, 8223.0),
            "FIn": flow_in,
            "FOut": flow_out,
            "MRFlow": flow_in - flow_out,
            "FRate": -flow_out,
            "RoPen": 20 + rng.normal(0, 1, n),
            "WoBit": 39_700 + rng.normal(0, 30, n),
            "STP": np.full(n, 13_798.08),
            "WellDepth": depth,
        }
    )
    # start-up row of zeros, like the real files
    df.loc[0, ["FDensity", "BDepth", "BSize", "MVis", "FRate"]] = 0.0
    # three duplicate rows at the end
    return pd.concat([df, df.tail(3)], ignore_index=True)


def csv_bytes(df: pd.DataFrame, sep: str = ",") -> bytes:
    return df.to_csv(index=False, sep=sep).encode()


# --- Loaders ----------------------------------------------------------------------------


def test_load_csv_and_semicolon_csv() -> None:
    df = drilling_frame(50)
    assert load_table(csv_bytes(df), "a.csv").shape == df.shape
    assert load_table(csv_bytes(df, ";"), "a.csv").shape == df.shape


def test_load_excel(tmp_path: Path) -> None:
    df = drilling_frame(20)
    buffer = io.BytesIO()
    df.to_excel(buffer, index=False, sheet_name="Log")
    assert load_table(buffer.getvalue(), "a.xlsx", "Log").shape == df.shape


@pytest.mark.parametrize(("data", "name"), [(b"", "a.csv"), (b"x,y\n1,2", "a.pdf")])
def test_bad_files_rejected(data: bytes, name: str) -> None:
    with pytest.raises(DataLoadError):
        load_table(data, name)


# --- Column mapper ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("header", "canonical"),
    [
        ("RoPen", "rop"),
        ("ROP", "rop"),
        ("Rate of Penetration", "rop"),
        ("WOB", "wob"),
        ("FPress", "formation_pressure"),
        ("WBoPress", "bottomhole_pressure"),
        ("ActiveGL", "pit_gain"),
        ("Hook Load", "hook_load"),
    ],
)
def test_known_headers_recognised(header: str, canonical: str) -> None:
    assert match_column(header).canonical == canonical


def test_unit_in_header_wins() -> None:
    m = match_column("ROP (m/hr)")
    assert (m.canonical, m.unit, m.unit_source) == ("rop", "m/hr", "header")


def test_fuzzy_match_is_flagged() -> None:
    m = match_column("Rate of Penetrtion")
    assert m.canonical == "rop" and m.match == "fuzzy" and "confirm" in m.note


@pytest.mark.parametrize(("value", "unit"), [(78.5, "lb/ft3"), (10.5, "ppg"), (1.26, "sg")])
def test_density_unit_inferred_from_values(value: float, unit: str) -> None:
    m = match_column("Mud Weight", pd.Series([value] * 10))
    assert m.unit == unit and m.unit_source == "inferred from values"


def test_flow_units_are_unknown_not_guessed() -> None:
    m = match_column("FIn")
    assert m.canonical == "flow_in" and m.unit is None and m.unit_source == "unknown"


def test_unrecognised_column() -> None:
    assert match_column("Operator Notes").canonical is None


def test_canonical_assigned_once() -> None:
    matches = map_columns(pd.DataFrame({"ROP": [1], "RoPen": [2]}))
    assert [m.canonical for m in matches] == ["rop", None]


# --- Quality report ---------------------------------------------------------------------


@pytest.fixture
def report_and_frame() -> tuple[object, pd.DataFrame]:
    df = drilling_frame()
    return build_report(df, map_columns(df)), df


def test_report_finds_planted_issues(report_and_frame: tuple) -> None:  # type: ignore[type-arg]
    report, df = report_and_frame
    assert report.startup_rows == [0]
    assert len(report.duplicate_rows) == 3
    assert "STP" in report.constant_columns
    assert ("BDepth", "WellDepth") in report.identical_columns
    assert {"FRate = -FOut", "FOut = -FRate"} & set(report.derived_columns)
    assert any(
        {"FIn", "FOut", "MRFlow"}
        <= set(r.replace("=", " ").replace("-", " ").replace("+", " ").split())
        for r in report.derived_columns
    )
    assert report.depth_monotonic is True
    assert report.counts["error"] == 0  # start-up zeros must not trigger range errors


def test_kick_step_is_level_shift_not_outlier(report_and_frame: tuple) -> None:  # type: ignore[type-arg]
    report, _ = report_and_frame
    assert "FOut" in report.level_shifts
    assert "FOut" not in report.outliers


def test_isolated_spike_is_outlier() -> None:
    df = drilling_frame()
    df.loc[100, "RoPen"] = 500.0
    report = build_report(df, map_columns(df))
    assert report.outliers.get("RoPen") == [100]


def test_missing_values_reported() -> None:
    df = drilling_frame()
    df.loc[5:9, "RoPen"] = np.nan
    assert build_report(df, map_columns(df)).missing == {"RoPen": 5}


# --- Cleaning ---------------------------------------------------------------------------


def test_cleaning_never_mutates_input(report_and_frame: tuple) -> None:  # type: ignore[type-arg]
    report, df = report_and_frame
    before = df.copy()
    codes = [s.code for s in propose_steps(report)]
    cleaned, log = apply_steps(df, report, codes)
    pd.testing.assert_frame_equal(df, before)
    assert len(cleaned) == len(df) - 1 - 3
    assert "WellDepth" not in cleaned.columns
    assert [entry.code for entry in log][:2] == ["drop_startup_rows", "drop_duplicates"]


def test_constant_column_removal_not_recommended(report_and_frame: tuple) -> None:  # type: ignore[type-arg]
    report, _ = report_and_frame
    step = next(s for s in propose_steps(report) if s.code == "drop_constant_columns")
    assert step.recommended is False


# --- Service: storage, versions, integrity ----------------------------------------------


@pytest.fixture
def service() -> DatasetService:
    return DatasetService(get_settings())


def test_ingest_stores_raw_unchanged_and_dedupes(service: DatasetService) -> None:
    data = csv_bytes(drilling_frame())
    info = service.ingest(data, "Kick Detection.csv")
    raw = next(get_settings().raw_data_dir.iterdir())
    assert raw.read_bytes() == data
    assert service.ingest(data, "copy.csv").id == info.id
    assert len(service.list_datasets()) == 1


def test_cleaned_version_keeps_original(service: DatasetService) -> None:
    info = service.ingest(csv_bytes(drilling_frame()), "k.csv")
    v1 = service.create_cleaned_version(info.id, ["drop_startup_rows", "drop_duplicates"])
    assert (v1.version, v1.parent_version) == (1, 0)
    assert len(service.load(info.id, 0)) == 303
    assert len(service.load(info.id, 1)) == 299
    assert service.verify_raw(info.id)


def test_tampered_raw_file_detected(service: DatasetService) -> None:
    info = service.ingest(csv_bytes(drilling_frame()), "k.csv")
    raw = next(get_settings().raw_data_dir.iterdir())
    raw.chmod(0o644)
    raw.write_bytes(raw.read_bytes() + b"\n1,2,3")
    assert service.verify_raw(info.id) is False


def test_datasets_persist_across_service_instances(service: DatasetService) -> None:
    service.ingest(csv_bytes(drilling_frame()), "k.csv")
    assert len(DatasetService(get_settings()).list_datasets()) == 1


def test_empty_cleaning_selection_rejected(service: DatasetService) -> None:
    info = service.ingest(csv_bytes(drilling_frame()), "k.csv")
    with pytest.raises(ValueError):
        service.create_cleaned_version(info.id, [])


# --- Optional: the real DataDRILL files -------------------------------------------------

DATADRILL_DIR = Path(os.environ.get("PETROAI_DATADRILL_DIR", "tests/fixtures/datadrill"))


@pytest.mark.skipif(
    not (DATADRILL_DIR / "Kick_Detection.csv").is_file(), reason="DataDRILL files not present"
)
def test_real_kick_file_report() -> None:
    df = load_table((DATADRILL_DIR / "Kick_Detection.csv").read_bytes(), "Kick_Detection.csv")
    report = build_report(df, map_columns(df))
    assert report.startup_rows == [0]
    assert len(report.duplicate_rows) == 5
    assert {"FRate = -FOut", "FOut = -FRate"} & set(report.derived_columns)
    assert {"FOut", "ActiveGL"} <= set(report.level_shifts)
    assert report.counts["error"] == 0


@pytest.mark.skipif(
    not (DATADRILL_DIR / "Formation_Pressure_Prediction.csv").is_file(),
    reason="DataDRILL files not present",
)
def test_real_pressure_file_report() -> None:
    path = DATADRILL_DIR / "Formation_Pressure_Prediction.csv"
    df = load_table(path.read_bytes(), path.name)
    report = build_report(df, map_columns(df))
    assert report.startup_rows == [0]
    assert len(report.constant_columns) == 10
    assert "FPress" in report.level_shifts
    assert report.counts["error"] == 0
