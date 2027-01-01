"""Validate reservoir, PVT and material-balance calculations.

Three kinds of check:
1. Hand-worked values from the published equations (shown in comments).
2. Published table values (exponential integral, Abramowitz and Stegun).
3. Physical consistency (inverse correlations agree, Ei matches its log approximation,
   material balance recovers a known OOIP).
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from scipy.special import expi

from petroai.engineering.fluids import pvt
from petroai.engineering.reservoir import flow, rock
from petroai.engineering.reservoir.material_balance import havlena_odeh
from petroai.engineering.results import CalculationError

# --- Rock -------------------------------------------------------------------------------


def test_porosity_density_log() -> None:
    # (2.65 - 2.40) / (2.65 - 1.0) = 0.25 / 1.65 = 0.151515
    assert rock.porosity_density_log(2.40).value == pytest.approx(0.151515, abs=1e-6)


def test_core_permeability_darcy_units() -> None:
    # k = 0.5 x 1 x 5 / (2 x 1) = 1.25 darcy = 1,250 md
    assert rock.core_permeability(0.5, 1.0, 5.0, 2.0, 1.0).value == pytest.approx(1250.0)


def test_archie() -> None:
    # Sw = (1 x 0.05 / (0.2^2 x 20))^(1/2) = (0.0625)^0.5 = 0.25
    assert rock.archie_water_saturation(20, 0.05, 0.2).value == pytest.approx(0.25)


def test_archie_caps_at_one() -> None:
    r = rock.archie_water_saturation(0.5, 0.1, 0.1)
    assert r.value == 1.0 and any("capped" in a for a in r.assumptions)


def test_volumetric_ooip() -> None:
    # 7758 x 640 x 50 x 0.2 x 0.75 / 1.2 = 31,032,000 STB
    assert rock.volumetric_ooip(640, 50, 0.2, 0.25, 1.2).value == pytest.approx(31_032_000)


# --- Flow -------------------------------------------------------------------------------


def test_darcy_linear() -> None:
    # 0.001127 x 100 x 5000 x 500 / (1 x 1 x 1000) = 281.75
    assert flow.darcy_linear(100, 5000, 500, 1.0, 1000).value == pytest.approx(281.75)


def test_radial_steady_state() -> None:
    # ln(1000/0.328) = 8.02234 ; 10,620 / (1.5 x 1.2 x 8.02234) = 735.45 STB/d
    r = flow.radial_steady_state(50, 30, 2000, 1000, 1.5, 1.2, 1000, 0.328)
    assert r.value == pytest.approx(735.45, abs=0.05)


def test_skin_reduces_rate() -> None:
    clean = flow.radial_steady_state(50, 30, 2000, 1000, 1.5, 1.2, 1000, 0.328).value
    damaged = flow.radial_steady_state(50, 30, 2000, 1000, 1.5, 1.2, 1000, 0.328, skin=5).value
    # ratio = ln(re/rw) / (ln(re/rw) + 5) = 8.02234 / 13.02234 = 0.61604
    assert damaged / clean == pytest.approx(0.61604, abs=1e-4)


def test_pseudo_steady_state_and_pi() -> None:
    r = flow.radial_pseudo_steady_state(50, 30, 2000, 1000, 1.5, 1.2, 1000, 0.328)
    # denominator 8.02234 - 0.75 = 7.27234 ; q = 10,620 / (1.8 x 7.27234) = 811.29
    assert r.value == pytest.approx(811.29, abs=0.05)
    assert r.extra["J"].value == pytest.approx(0.81129, abs=1e-4)


def test_productivity_index() -> None:
    r = flow.productivity_index(500, 3000, 2000)  # 500 / 1000 = 0.5 ; AOF = 1,500
    assert r.value == 0.5 and r.extra["aof"].value == 1500


def test_skin_pressure_drop() -> None:
    # 141.2 x 300 x 1.5 x 1.25 x 5 / (60 x 15) = 441.25 psi
    assert flow.skin_pressure_drop(300, 1.5, 1.25, 60, 15, 5).value == pytest.approx(441.25)


@pytest.mark.parametrize(("x", "e1"), [(0.1, 1.82292), (1.0, 0.21938), (0.01, 4.03793)])
def test_exponential_integral_matches_tables(x: float, e1: float) -> None:
    # Ei(-x) = -E1(x); values from Abramowitz and Stegun, Table 5.1
    assert -expi(-x) == pytest.approx(e1, abs=1e-5)


def test_line_source_matches_log_approximation_at_wellbore() -> None:
    # For x < 0.01, p = pi - 162.6 q mu B/(k h) [log t + log(k/(phi mu ct rw^2)) - 3.23]
    args = {
        "pi_psi": 4000,
        "q_stb_d": 300,
        "b_rb_stb": 1.25,
        "mu_cp": 1.5,
        "k_md": 60,
        "h_ft": 15,
        "phi": 0.15,
        "ct_per_psi": 12e-6,
        "r_ft": 0.25,
        "t_hr": 10,
        "rw_ft": 0.25,
    }
    p_ei = flow.line_source(**args).value
    p_log = 4000 - 162.6 * 300 * 1.5 * 1.25 / (60 * 15) * (
        math.log10(10) + math.log10(60 / (0.15 * 1.5 * 12e-6 * 0.25**2)) - 3.23
    )
    assert p_ei == pytest.approx(p_log, abs=1.5)


def test_line_source_pressure_recovers_with_distance_and_flags_boundaries() -> None:
    radii = np.array([0.25, 10, 100, 1000])
    p = flow.line_source_pressure(4000, 300, 1.25, 1.5, 60, 15, 0.15, 12e-6, radii, 10)
    assert np.all(np.diff(p) > 0) and p[-1] == pytest.approx(4000, abs=1)
    late = flow.line_source(4000, 300, 1.25, 1.5, 60, 15, 0.15, 12e-6, 0.25, 5000, 0.25, re_ft=1000)
    assert any("boundary" in a for a in late.assumptions)


# --- PVT ----------------------------------------------------------------------------------


def test_standing_rs_and_pb_are_inverse() -> None:
    # Standing's published Rs exponent 1.2048 is 1/0.83 rounded (1.204819...), so the two
    # directions agree to about 1 part in 10,000 rather than exactly.
    rs = pvt.standing_rs(2500, 35, 200, 0.75)
    assert pvt.standing_pb(rs, 35, 200, 0.75) == pytest.approx(2500, rel=2e-4)


def test_standing_pb_hand_case() -> None:
    # Rs=600, gg=0.8, API=35, T=200: a = 0.182 - 0.4375 = -0.2555
    # 750^0.83 = 243.4 ; x 10^-0.2555 (0.5551) = 135.1 ; - 1.4 = 133.7 ; x 18.2 = 2,434
    expected = 18.2 * (750**0.83 * 10**-0.2555 - 1.4)
    assert pvt.bubble_point(600, 35, 200, 0.8).value == pytest.approx(expected)
    assert expected == pytest.approx(2434.2, abs=0.5)


def test_standing_bo_hand_case() -> None:
    # gamma_o = 141.5/166.5 = 0.84985 ; 600 x (0.8/0.84985)^0.5 = 582.14 ; + 250 = 832.14
    # 832.14^1.2 = 3,195.1 ; Bo = 0.9759 + 0.00012 x 3,195.1 = 1.3593
    gamma_o = 141.5 / 166.5
    term = 600 * (0.8 / gamma_o) ** 0.5 + 1.25 * 200
    assert pvt.standing_bo(600, 35, 200, 0.8) == pytest.approx(0.9759 + 0.00012 * term**1.2)
    assert pvt.standing_bo(600, 35, 200, 0.8) == pytest.approx(1.3593, abs=5e-4)


def test_beggs_robinson_dead_oil_hand_case() -> None:
    # x = 200^-1.163 exp(6.9824 - 0.04658 x 35) = 0.44514 ; mu = 10^x - 1 = 1.787 cP
    assert pvt.beggs_robinson_dead_oil(35, 200) == pytest.approx(1.787, abs=0.002)


def test_black_oil_table_behaviour() -> None:
    pb, pts = pvt.black_oil_table([1000, 2000, 3000, 4000], 35, 200, 0.8, 600)
    below = [p for p in pts if p.saturated]
    above = [p for p in pts if not p.saturated]
    assert below and above
    assert all(a.rs < b.rs for a, b in zip(below, below[1:], strict=False))  # Rs rises to pb
    assert all(p.rs == 600 for p in above)  # constant above pb
    assert above[0].bo > above[-1].bo  # Bo shrinks above pb (compression)
    assert below[0].mu_o > below[-1].mu_o  # more gas in solution = thinner oil


def test_pvt_range_warning() -> None:
    r = pvt.bubble_point(600, 12, 200, 0.8)
    assert any("outside Standing's data range" in a for a in r.assumptions)


def test_gas_fvf() -> None:
    # 0.02827 x 0.85 x 659.67 / 2000 = 0.0079265 ft3/scf
    assert pvt.gas_fvf(0.85, 200, 2000).value == pytest.approx(0.0079265, abs=1e-6)


# --- Material balance -----------------------------------------------------------------------


def test_havlena_odeh_recovers_known_ooip() -> None:
    n_true, boi, rsi, bgi = 10_000_000.0, 1.40, 700.0, 0.0008
    p = np.array([3500, 3200, 2900, 2600, 2300])
    bo = np.array([1.40, 1.38, 1.36, 1.34, 1.32])
    rs = np.array([700, 640, 580, 520, 460])
    bg = np.array([0.0008, 0.00088, 0.00097, 0.00108, 0.00122])
    rp = np.array([700, 900, 1100, 1300, 1500])
    eo = (bo - boi) + (rsi - rs) * bg
    efw = boi * (3e-6 * 0.2 + 4e-6) / 0.8 * (3500 - p)
    f = n_true * (eo + efw)
    np_cum = f / (bo + (rp - rs) * bg)
    data = pd.DataFrame({"pressure": p, "np": np_cum, "rp": rp, "bo": bo, "rs": rs, "bg": bg})
    res = havlena_odeh(data, boi, rsi, bgi)
    assert res.n_stb == pytest.approx(n_true, rel=1e-9) and res.r2 == pytest.approx(1.0)


def test_havlena_odeh_needs_columns() -> None:
    with pytest.raises(CalculationError):
        havlena_odeh(pd.DataFrame({"pressure": [1]}), 1.2, 500, 0.001)


@pytest.mark.parametrize(
    "call",
    [
        lambda: rock.porosity_from_volumes(5, 4),
        lambda: rock.volumetric_ooip(640, 50, 1.2, 0.2, 1.2),
        lambda: flow.radial_steady_state(50, 30, 1000, 2000, 1, 1, 1000, 0.3),
        lambda: flow.radial_steady_state(50, 30, 2000, 1000, 1, 1, 0.2, 0.3),
        lambda: flow.productivity_index(100, 1000, 1000),
    ],
)
def test_invalid_inputs_rejected(call) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(CalculationError):
        call()
