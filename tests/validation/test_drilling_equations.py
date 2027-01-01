"""Validate drilling equations against hand-calculated reference cases.

Each expected value is worked by hand from the published equation (shown in the
comment) so a regression in the code cannot silently change a result.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from petroai.engineering.drilling.equations import (
    corrected_d_exponent,
    d_exponent,
    d_exponent_series,
    equivalent_circulating_density,
    hydrostatic_pressure,
    mechanical_specific_energy,
    mse_series,
)
from petroai.engineering.results import CalculationError
from petroai.units.conversions import convert, density_to_ppg


def test_hydrostatic_textbook_case() -> None:
    # 0.052 x 10 ppg x 10,000 ft = 5,200 psi (Bourgoyne et al., Ch. 4)
    r = hydrostatic_pressure(10.0, 10_000.0)
    assert r.value == pytest.approx(5_200.0)
    assert r.unit == "psi" and "0.052" in r.equation_latex


def test_hydrostatic_datadrill_case() -> None:
    # 78.547 lb/ft3 = 10.5003 ppg; 0.052 x 10.5003 x 12,650 = 6,907.1 psi
    mw = density_to_ppg(78.547, "lb/ft3")
    assert mw == pytest.approx(10.5003, abs=1e-4)
    assert hydrostatic_pressure(mw, 12_650).value == pytest.approx(6_907.1, abs=0.2)


def test_ecd_case() -> None:
    # 10 + 200 / (0.052 x 10,000) = 10.3846 ppg
    r = equivalent_circulating_density(10.0, 200.0, 10_000.0)
    assert r.value == pytest.approx(10.3846, abs=1e-4)


def test_mse_teale_case() -> None:
    # 4 x 20,000 / (pi x 8.5^2) = 352.45 psi
    # 480 x 10,000 x 120 / (8.5^2 x 50) = 159,446.4 psi
    r = mechanical_specific_energy(20_000, 8.5, 10_000, 120, 50)
    assert r.extra["axial"].value == pytest.approx(352.45, abs=0.01)
    assert r.extra["rotary"].value == pytest.approx(159_446.37, abs=0.5)
    assert r.value == pytest.approx(159_798.8, abs=0.5)


def test_d_exponent_jorden_shirley_case() -> None:
    # R=30 ft/hr, N=100 rpm, W=30,000 lbf, D=12.25 in
    # log10(30/6000) = -2.30103 ; log10(360,000/12.25e6) = -1.53181 ; d = 1.50216
    r = d_exponent(30, 100, 30_000, 12.25)
    expected = math.log10(30 / 6000) / math.log10(12 * 30_000 / (1e6 * 12.25))
    assert r.value == pytest.approx(expected) == pytest.approx(1.50216, abs=1e-4)


def test_corrected_d_exponent_case() -> None:
    # dc = 1.50216 x 9.0 / 10.5 = 1.28757
    assert corrected_d_exponent(1.50216, 9.0, 10.5).value == pytest.approx(1.28757, abs=1e-4)


def test_series_match_scalar_functions() -> None:
    scalar_mse = mechanical_specific_energy(20_000, 8.5, 10_000, 120, 50).value
    assert mse_series([20_000], [8.5], [10_000], [120], [50])[0] == pytest.approx(scalar_mse)
    scalar_d = d_exponent(30, 100, 30_000, 12.25).value
    assert d_exponent_series([30], [100], [30_000], [12.25])[0] == pytest.approx(scalar_d)


def test_series_return_nan_for_invalid_rows() -> None:
    assert np.isnan(mse_series([1], [8.5], [1], [1], [0])[0])  # ROP = 0
    assert np.isnan(d_exponent_series([0], [100], [30_000], [12.25])[0])


@pytest.mark.parametrize(
    "call",
    [
        lambda: hydrostatic_pressure(0, 1000),
        lambda: hydrostatic_pressure(10, -1),
        lambda: mechanical_specific_energy(1, 8.5, 1, 1, 0),
        lambda: d_exponent(30, 100, 0, 12.25),
        lambda: d_exponent(10_000, 1, 30_000, 12.25),
    ],
)
def test_invalid_inputs_rejected(call) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(CalculationError):
        call()


def test_unit_conversions() -> None:
    assert density_to_ppg(1.0, "sg") == pytest.approx(8.3454, abs=1e-4)
    assert density_to_ppg(10.0, "ppg") == 10.0
    assert convert(1.0, "bar", "psi") == pytest.approx(14.5038, abs=1e-4)
    assert convert(1000.0, "ft", "m") == pytest.approx(304.8)
    with pytest.raises(ValueError):
        density_to_ppg(1.0, "kg/m3")
