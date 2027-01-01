"""Validate Arps decline and IPR calculations (hand-worked and numerical checks)."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.integrate import quad

from petroai.engineering.production.decline import (
    arps_cumulative,
    arps_rate,
    eur_result,
    fit_decline,
    time_to_rate,
)
from petroai.engineering.production.ipr import composite_ipr_rates, ipr_from_test
from petroai.engineering.results import CalculationError

# --- Arps --------------------------------------------------------------------------------


def test_exponential_hand_case() -> None:
    # q(365) = 1000 e^-0.365 = 694.19 ; Np = (1000 - 694.19) / 0.001 = 305,808
    assert arps_rate(365, 1000, 0.001, 0)[()] == pytest.approx(694.19, abs=0.01)
    assert arps_cumulative(365, 1000, 0.001, 0)[()] == pytest.approx(305_808, abs=5)


@pytest.mark.parametrize("b", [0.0, 0.3, 0.5, 0.8, 1.0])
def test_cumulative_matches_numerical_integration(b: float) -> None:
    qi, di, t = 1200.0, 0.002, 1500.0
    numeric, _ = quad(lambda x: float(arps_rate(x, qi, di, b)), 0, t)
    assert arps_cumulative(t, qi, di, b)[()] == pytest.approx(numeric, rel=1e-8)


def test_time_to_economic_limit() -> None:
    # exponential: ln(1000/50) / 0.001 = 2,995.73 days
    assert time_to_rate(50, 1000, 0.001, 0) == pytest.approx(2995.73, abs=0.01)
    # hyperbolic b=0.5: ((1000/50)^0.5 - 1) / (0.5 x 0.001) = 6,944.27 days
    assert time_to_rate(50, 1000, 0.001, 0.5) == pytest.approx(6944.27, abs=0.01)
    t = time_to_rate(50, 1000, 0.001, 0.5)
    assert arps_rate(t, 1000, 0.001, 0.5)[()] == pytest.approx(50)


@pytest.mark.parametrize(
    ("model", "b"), [("exponential", 0.0), ("hyperbolic", 0.6), ("harmonic", 1.0)]
)
def test_fit_recovers_known_parameters(model: str, b: float) -> None:
    t = np.arange(0, 60 * 30.4, 30.4)  # 60 months
    q = arps_rate(t, 1500, 0.0015, b)
    fit = fit_decline(t, q, model)
    assert fit.qi == pytest.approx(1500, rel=1e-3)
    assert fit.di == pytest.approx(0.0015, rel=1e-3)
    assert fit.b == pytest.approx(b, abs=1e-3)
    assert fit.hindcast_mape is not None and fit.hindcast_mape < 1e-3


def test_fit_ignores_shut_ins_and_reports_hindcast_error() -> None:
    rng = np.random.default_rng(1)
    t = np.arange(0, 48 * 30.4, 30.4)
    q = arps_rate(t, 1000, 0.002, 0.5) * rng.normal(1, 0.05, len(t))
    q[[10, 11, 25]] = 0.0
    fit = fit_decline(t, q, "hyperbolic")
    assert 0.2 < fit.b < 0.8
    assert fit.hindcast_mape is not None and fit.hindcast_mape < 0.15


def test_fit_needs_enough_points() -> None:
    with pytest.raises(CalculationError):
        fit_decline([0, 30, 60], [100, 90, 80])


def test_eur_is_produced_plus_remaining() -> None:
    fit = fit_decline(
        np.arange(0, 1800, 30.0), arps_rate(np.arange(0, 1800, 30.0), 1000, 0.001, 0), "exponential"
    )
    r = eur_result(fit, economic_limit=50, produced_to_date=0, elapsed_days=0)
    # from t=0: (1000 - 50) / 0.001 = 950,000
    assert r.value == pytest.approx(950_000, rel=1e-3)
    r2 = eur_result(fit, 50, produced_to_date=300_000, elapsed_days=365)
    remaining = (float(arps_rate(365, 1000, 0.001, 0)) - 50) / 0.001
    assert r2.extra["remaining"].value == pytest.approx(remaining, rel=1e-3)
    assert r2.value == pytest.approx(300_000 + remaining, rel=1e-3)


# --- IPR ----------------------------------------------------------------------------------


def test_vogel_hand_case() -> None:
    # x = 0.8 ; 1 - 0.16 - 0.512 = 0.328 ; qmax = 350 / 0.328 = 1,067.07
    r = ipr_from_test(2500, 350, 2000)
    assert r.value == pytest.approx(1067.07, abs=0.01)


def test_composite_test_above_pb() -> None:
    # J = 600 / 500 = 1.2 ; qb = 1,200 ; qmax = 1,200 + 1.2 x 3000 / 1.8 = 3,200
    r = ipr_from_test(4000, 600, 3500, pb_psi=3000)
    assert r.extra["J"].value == pytest.approx(1.2)
    assert r.value == pytest.approx(3200)


def test_composite_test_below_pb() -> None:
    # Vogel term at 2000/3000: 1 - 0.13333 - 0.35556 = 0.51111
    # J = 1500 / (1000 + 1666.67 x 0.51111) = 1500 / 1851.85 = 0.8100 ; qmax = 810 + 1350
    r = ipr_from_test(4000, 1500, 2000, pb_psi=3000)
    assert r.extra["J"].value == pytest.approx(0.81, abs=1e-4)
    assert r.value == pytest.approx(2160, abs=0.2)


def test_composite_curve_is_continuous_and_reproduces_test() -> None:
    j, pr, pb = 0.81, 4000.0, 3000.0
    q = composite_ipr_rates([pb + 1e-6, pb - 1e-6, 0.0, 2000.0], pr, pb, j)
    assert q[0] == pytest.approx(q[1], abs=1e-3)  # continuous at pb
    assert q[2] == pytest.approx(j * (pr - pb) + j * pb / 1.8)  # qmax at pwf = 0
    assert q[3] == pytest.approx(1500, abs=0.5)  # passes through the test point


@pytest.mark.parametrize("args", [(0, 100, 50), (2500, 100, 2600), (2500, -5, 1000)])
def test_ipr_invalid(args: tuple[float, float, float]) -> None:
    with pytest.raises(CalculationError):
        ipr_from_test(*args)


def test_vogel_reduces_to_zero_at_reservoir_pressure() -> None:
    r = ipr_from_test(2500, 350, 2000)
    assert math.isclose(
        composite_ipr_rates([2500.0], 2500, 2500, r.extra["J"].value)[0], 0, abs_tol=1e-9
    )
