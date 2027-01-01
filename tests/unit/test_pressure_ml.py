"""Phase 7 tests: pressure equations and profile, ML pipeline, leakage checks, label audit."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from petroai.analytics.drilling_analysis import analyse, correlation_table
from petroai.analytics.pressure_analysis import pressure_profile
from petroai.config.settings import get_settings
from petroai.data.column_mapper import map_columns
from petroai.engineering.pressure.equations import eaton_pore_pressure, pressure_gradient
from petroai.engineering.results import CalculationError
from petroai.ml import label_audit
from petroai.ml.leakage import check_leakage, target_derived_features
from petroai.ml.persistence import list_models, load_model, save_model
from petroai.ml.pipeline import MODEL_FACTORIES, Metrics, classify_cv, cross_validate
from petroai.ml.splitting import make_folds, neighbour_leak_share
from petroai.services.dataset_service import DatasetService
from petroai.services.pressure_service import PressureService
from tests.unit.test_drilling_analysis import kick_frame

# --- Equations (hand-worked reference values) -------------------------------------------


def test_gradient_and_emw() -> None:
    r = pressure_gradient(5_200, 10_000)  # 0.52 psi/ft ; 0.52 / 0.052 = 10.0 ppg
    assert r.value == pytest.approx(0.52) and r.extra["emw"].value == pytest.approx(10.0)


def test_eaton_resistivity() -> None:
    # 1.0 - (1.0 - 0.465) x 0.5^1.2 = 1.0 - 0.535 x 0.435275 = 0.767128 psi/ft
    r = eaton_pore_pressure(1.0, 0.465, observed=1.0, normal_trend=2.0)
    assert r.value == pytest.approx(0.767128, abs=1e-5)


def test_eaton_sonic_uses_inverse_ratio() -> None:
    # normal/observed = 80/100 = 0.8 ; 1 - 0.535 x 0.8^3 = 1 - 0.535 x 0.512 = 0.72608
    r = eaton_pore_pressure(1.0, 0.465, observed=100, normal_trend=80, method="sonic")
    assert r.value == pytest.approx(0.72608, abs=1e-5)


def test_eaton_normal_trend_returns_normal_pressure() -> None:
    assert eaton_pore_pressure(1.0, 0.465, 2.0, 2.0).value == pytest.approx(0.465)


@pytest.mark.parametrize("kwargs", [{"method": "magic"}, {"normal_gradient": 1.1}])
def test_eaton_invalid(kwargs: dict) -> None:  # type: ignore[type-arg]
    args = {
        "overburden_gradient": 1.0,
        "normal_gradient": 0.465,
        "observed": 1.0,
        "normal_trend": 2.0,
        **kwargs,
    }
    with pytest.raises(CalculationError):
        eaton_pore_pressure(**args)


# --- Pressure profile -------------------------------------------------------------------


def test_profile_classifies_regimes() -> None:
    depth = np.linspace(10_000, 10_300, 300)
    fp = np.where(depth < 10_100, 0.465, np.where(depth < 10_200, 0.60, 0.35)) * depth
    prof = pressure_profile(pd.DataFrame({"bit_tvd": depth, "formation_pressure": fp}))
    assert prof is not None
    assert [z.classification for z in prof.zones] == [
        "normal",
        "abnormal (over)pressure",
        "subnormal pressure",
    ]
    assert prof.zones[1].mean_emw_ppg == pytest.approx(0.60 / 0.052, abs=0.01)


def test_profile_needs_formation_pressure() -> None:
    assert pressure_profile(pd.DataFrame({"bit_tvd": [1.0, 2.0]})) is None


# --- Splitting ----------------------------------------------------------------------------


def test_block_folds_are_contiguous_and_cover_all_rows() -> None:
    folds = make_folds(100, "block", 5)
    assert sorted(np.concatenate([f.test for f in folds]).tolist()) == list(range(100))
    assert all(np.all(np.diff(f.test) == 1) for f in folds)


def test_random_split_leaks_neighbours_block_does_not() -> None:
    assert neighbour_leak_share(make_folds(1000, "random", 5)) > 0.9
    assert neighbour_leak_share(make_folds(1000, "block", 5)) < 0.01


def test_well_split_requires_groups() -> None:
    with pytest.raises(ValueError):
        make_folds(100, "well", 5)
    folds = make_folds(100, "well", 5, pd.Series(np.repeat(list("ABCDE"), 20)))
    assert all(len(set(np.repeat(list("ABCDE"), 20)[f.test])) == 1 for f in folds)


# --- Pipeline ------------------------------------------------------------------------------


def linear_frame(n: int = 400) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    x1, x2 = rng.normal(0, 1, n), rng.normal(0, 1, n)
    return pd.DataFrame({"x1": x1, "x2": x2, "y": 3 * x1 - 2 * x2 + rng.normal(0, 0.1, n)})


@pytest.mark.slow
def test_pipeline_learns_a_real_relationship_on_held_out_blocks() -> None:
    run = cross_validate(linear_frame(), "y", ["x1", "x2"], list(MODEL_FACTORIES), "block", 5)
    best = run.table().iloc[0]
    assert best["Model"] == "Linear Regression" and best["R²"] > 0.99
    assert all(np.isfinite(r.predictions).all() for r in run.results)


def test_target_cannot_be_feature() -> None:
    with pytest.raises(ValueError):
        cross_validate(linear_frame(), "y", ["y", "x1"], ["Linear Regression"])


def test_fold_r2_undefined_for_constant_target() -> None:
    assert np.isnan(Metrics.of(np.full(10, 5.0), np.arange(10.0)).r2)


def stepped_frame(n: int = 1000) -> pd.DataFrame:
    """Like DataDRILL: target is a step function of depth; features drift with depth."""
    rng = np.random.default_rng(5)
    depth = np.linspace(12_678, 12_686, n)
    # Five zig-zag levels aligned with the five CV blocks, so every test block holds a
    # pressure level the model never saw (as with real formation changes).
    block = np.minimum((np.arange(n) * 5) // n, 4)
    target = np.array([6796.0, 4693.0, 8224.0, 5200.0, 7603.0])[block]
    return pd.DataFrame(
        {
            "depth": depth,
            "target": target,
            "drift": depth * 3 + rng.normal(0, 0.5, n),
            "noise": rng.normal(0, 1, n),
            "derived": 6956.0 - target,
        }
    )


@pytest.mark.slow
def test_leakage_check_exposes_random_split_inflation() -> None:
    report = check_leakage(
        stepped_frame(), "target", ["drift", "noise"], "block", 5, position_column="depth"
    )
    checks = {f.check: f for f in report.findings}
    assert report.random_r2 is not None and report.honest_r2 is not None
    assert report.random_r2 > 0.7 and report.honest_r2 < 0  # inflated vs honest
    assert checks["Random vs honest split"].severity == "critical"
    assert "Position as a proxy" in checks
    assert "Extrapolation" in checks
    assert not report.credible


def test_derived_feature_detected() -> None:
    assert target_derived_features(stepped_frame(), "target", ["derived", "noise"]) == ["derived"]


def test_model_save_and_load(tmp_path: Path) -> None:
    run = cross_validate(linear_frame(), "y", ["x1", "x2"], ["Linear Regression"], "block", 5)
    path = save_model(run, run.results[0], tmp_path, {"id": 1}, leakage_credible=True)
    model, meta = load_model(path, tmp_path)
    assert meta["features"] == ["x1", "x2"] and meta["leakage_checks_passed"] is True
    assert meta["split_strategy"] == "block"
    assert model.predict(np.array([[1.0, 0.0]]))[0] == pytest.approx(3.0, abs=0.1)
    assert list_models(tmp_path) == [path]


# --- Label audit --------------------------------------------------------------------------


def multi_event_frame(n_events: int = 6, n: int = 3000) -> tuple[pd.DataFrame, pd.Series]:
    df = kick_frame(n, kick_at=n + 1, break_at=n + 1)  # quiet base log
    labels = pd.Series(0, index=df.index)
    for k in range(n_events):
        start = 200 + k * (n - 400) // n_events
        df.loc[start : start + 60, "FOut"] += 0.5
        df.loc[start : start + 60, "ActiveGL"] += np.linspace(0, 6, 61)
        labels.loc[start : start + 60] = 1
    df["Kick"] = labels
    return df, labels


def analysis_of(df: pd.DataFrame):  # type: ignore[no-untyped-def]
    return analyse(df, map_columns(df))


def test_no_labels_blocks_training() -> None:
    audit = label_audit.audit(None, analysis_of(kick_frame()), "none")
    assert not audit.eligible and "No label column" in audit.issues[0]


def test_derived_labels_are_circular_and_blocked() -> None:
    a = analysis_of(kick_frame())
    audit = label_audit.audit(label_audit.derive_labels(a), a, "derived")
    assert not audit.eligible
    assert any("circular" in i for i in audit.issues)
    assert audit.independent_events == 1


def test_good_file_labels_are_eligible() -> None:
    df, labels = multi_event_frame()
    a = analysis_of(df)
    audit = label_audit.audit(labels.astype(float), a, "file", "Kick")
    assert audit.independent_events == 6
    assert audit.agreement_positive is not None and audit.agreement_positive > 0.5
    assert audit.eligible, audit.issues


def test_single_event_file_labels_blocked() -> None:
    df, labels = multi_event_frame(n_events=1)
    audit = label_audit.audit(labels.astype(float), analysis_of(df), "file", "Kick")
    assert not audit.eligible and any("independent" in i for i in audit.issues)


def test_candidate_label_columns_and_binary_conversion() -> None:
    df = pd.DataFrame({"Kick": ["yes", "no"], "ROP": [1.0, 2.0], "Flag": [0, 1]})
    assert label_audit.candidate_label_columns(df) == ["Kick", "Flag"]
    assert label_audit.to_binary(df["Kick"]).tolist() == [1.0, 0.0]


@pytest.mark.slow
def test_classifier_on_verified_labels() -> None:
    df, labels = multi_event_frame()
    a = analysis_of(df)
    events = label_audit.positive_events(labels)
    res = classify_cv(a.data, labels, ["flow_in", "flow_out", "pit_gain", "rop"], events, 5)
    assert res.events_detected >= 4 and res.recall > 0.5


# --- Correlation fix ------------------------------------------------------------------------


def test_correlation_excludes_computed_duplicate_and_startup() -> None:
    df = kick_frame(300)
    df.loc[0, ["FDensity", "BSize"]] = 0.0  # start-up row
    a = analysis_of(df)
    a.excluded_rows = [0]
    corr = correlation_table(a)
    assert "overbalance_psi" not in corr and "ecd_ppg" not in corr
    assert "mud_density" not in corr  # constant once the start-up row is excluded
    assert not ({"measured_depth", "bit_tvd"} <= set(corr.columns))  # identical copies


# --- Service --------------------------------------------------------------------------------


def test_service_defaults_exclude_leaky_columns() -> None:
    svc = DatasetService(get_settings())
    info = svc.ingest(kick_frame().to_csv(index=False).encode(), "k.csv")
    ps = PressureService(svc)
    ws = ps.workspace(info.id)
    feats = ps.default_features(ws, "formation_pressure")
    assert "formation_pressure" not in feats and "overbalance_psi" not in feats
    assert "measured_depth" not in feats and "bit_tvd" not in feats
    assert ps.candidate_targets(ws)[0] == "formation_pressure"
    with pytest.raises(ValueError):
        ps.classify(ws, "__derived__", feats)


DATADRILL_DIR = Path(os.environ.get("PETROAI_DATADRILL_DIR", "tests/fixtures/datadrill"))


@pytest.mark.skipif(
    not (DATADRILL_DIR / "Formation_Pressure_Prediction.csv").is_file(),
    reason="DataDRILL files not present",
)
@pytest.mark.slow
def test_real_pressure_file_honest_vs_random() -> None:
    svc = DatasetService(get_settings())
    path = DATADRILL_DIR / "Formation_Pressure_Prediction.csv"
    info = svc.ingest(path.read_bytes(), path.name)
    ps = PressureService(svc)
    ws = ps.workspace(info.id)
    feats = ps.default_features(ws, "formation_pressure")
    run, report = ps.train(ws, "formation_pressure", feats, ["Random Forest"], "block", 5)
    assert report.random_r2 is not None and report.random_r2 > 0.9
    assert run.results[0].overall.r2 < 0.5
    assert not report.credible
    assert ws.profile is not None
    assert {z.classification for z in ws.profile.zones} >= {
        "abnormal (over)pressure",
        "subnormal pressure",
    }
