"""Arps decline-curve analysis.

q(t) = qi / (1 + b Di t)^(1/b)      hyperbolic, 0 < b < 1 (b = 1: harmonic)
q(t) = qi exp(-Di t)                exponential, b = 0

Time in days, Di in 1/day (nominal). Rates in any consistent unit per day.

References
- Arps, J.J. "Analysis of decline curves", Trans. AIME 160 (1945).
- Ahmed, T. *Reservoir Engineering Handbook*, 5th ed. (2019), Ch. 16.
- SPE Petroleum Resources Management System (PRMS, 2018): forecasts are estimates, not
  reserves, unless the PRMS criteria are met.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from scipy.optimize import curve_fit

from petroai.engineering.results import CalculationError, CalculationResult, Quantity

DAYS_PER_YEAR = 365.25
MODELS = ("exponential", "hyperbolic", "harmonic")


def arps_rate(t: npt.ArrayLike, qi: float, di: float, b: float) -> np.ndarray:
    t_arr = np.asarray(t, float)
    if b < 1e-6:
        result: np.ndarray = qi * np.exp(-di * t_arr)
    else:
        result = qi / (1 + b * di * t_arr) ** (1 / b)
    return result


def arps_cumulative(t: npt.ArrayLike, qi: float, di: float, b: float) -> np.ndarray:
    """Cumulative production from t = 0 (rate unit x days)."""
    q = arps_rate(t, qi, di, b)
    if b < 1e-6:
        result: np.ndarray = (qi - q) / di
    elif abs(b - 1) < 1e-6:
        result = qi / di * np.log(qi / q)
    else:
        result = qi**b / ((1 - b) * di) * (qi ** (1 - b) - q ** (1 - b))
    return result


def time_to_rate(q_limit: float, qi: float, di: float, b: float) -> float:
    """Days until the rate falls to q_limit."""
    if q_limit >= qi:
        return 0.0
    if b < 1e-6:
        return math.log(qi / q_limit) / di
    return float(((qi / q_limit) ** b - 1) / (b * di))


@dataclass(frozen=True)
class DeclineFit:
    model: str
    qi: float
    di: float  # 1/day
    b: float
    train_rmse: float
    hindcast_rmse: float | None  # on the held-out final part of the history
    hindcast_mape: float | None

    @property
    def annual_decline(self) -> float:
        """Nominal decline, fraction per year."""
        return self.di * DAYS_PER_YEAR


def _fit_one(t: np.ndarray, q: np.ndarray, model: str, b_max: float) -> tuple[float, float, float]:
    qi0 = float(q[: max(1, len(q) // 10)].mean())
    di0 = max(1e-5, float(np.log(q[0] / q[-1]) / (t[-1] - t[0] + 1e-9))) if q[-1] > 0 else 1e-3

    def log_model(tt: np.ndarray, log_qi: float, log_di: float, b: float) -> np.ndarray:
        rate = arps_rate(tt, math.exp(log_qi), math.exp(log_di), b)
        out: np.ndarray = np.log(np.maximum(rate, 1e-12))
        return out

    if model == "hyperbolic":
        p0 = [math.log(qi0), math.log(di0), 0.5]
        bounds = ([-50, -25, 1e-3], [50, 5, b_max])
        popt, _ = curve_fit(log_model, t, np.log(q), p0=p0, bounds=bounds, maxfev=20_000)
        return math.exp(popt[0]), math.exp(popt[1]), float(popt[2])
    fixed_b = 0.0 if model == "exponential" else 1.0

    def fixed(tt: np.ndarray, log_qi: float, log_di: float) -> np.ndarray:
        return log_model(tt, log_qi, log_di, fixed_b)

    popt, _ = curve_fit(
        fixed,
        t,
        np.log(q),
        p0=[math.log(qi0), math.log(di0)],
        bounds=([-50, -25], [50, 5]),
        maxfev=20_000,
    )
    return math.exp(popt[0]), math.exp(popt[1]), fixed_b


def fit_decline(
    t_days: npt.ArrayLike,
    rates: npt.ArrayLike,
    model: str = "hyperbolic",
    holdout_fraction: float = 0.2,
    b_max: float = 1.0,
) -> DeclineFit:
    """Fit on the early history, test on the most recent `holdout_fraction`, then refit on all.

    Zero or negative rates (shut-ins) are excluded. The hindcast error tells you how well
    the model forecasts data it has not seen.
    """
    if model not in MODELS:
        raise CalculationError(f"Unknown decline model '{model}'.")
    t = np.asarray(t_days, float)
    q = np.asarray(rates, float)
    keep = np.isfinite(t) & np.isfinite(q) & (q > 0)
    t, q = t[keep], q[keep]
    if len(q) < 6:
        raise CalculationError("Need at least 6 producing data points to fit a decline.")
    t = t - t[0]
    hind_rmse = hind_mape = None
    n_test = int(round(len(q) * holdout_fraction))
    if n_test >= 2 and len(q) - n_test >= 6:
        qi, di, b = _fit_one(t[:-n_test], q[:-n_test], model, b_max)
        pred = arps_rate(t[-n_test:], qi, di, b)
        actual = q[-n_test:]
        hind_rmse = float(np.sqrt(np.mean((pred - actual) ** 2)))
        hind_mape = float(np.mean(np.abs(pred - actual) / actual))
    qi, di, b = _fit_one(t, q, model, b_max)
    train_rmse = float(np.sqrt(np.mean((arps_rate(t, qi, di, b) - q) ** 2)))
    return DeclineFit(model, qi, di, b, train_rmse, hind_rmse, hind_mape)


def eur_result(
    fit: DeclineFit,
    economic_limit: float,
    produced_to_date: float,
    elapsed_days: float,
    rate_unit: str = "STB/d",
) -> CalculationResult:
    """Remaining and ultimate recovery from the fitted decline down to an economic limit."""
    if economic_limit <= 0:
        raise CalculationError("Economic limit must be positive.")
    t_end = time_to_rate(economic_limit, fit.qi, fit.di, fit.b)
    unit = rate_unit.replace("/d", "")
    q_now = float(arps_rate(elapsed_days, fit.qi, fit.di, fit.b))
    cum_end = float(arps_cumulative(t_end, fit.qi, fit.di, fit.b))
    cum_now = float(arps_cumulative(min(elapsed_days, t_end), fit.qi, fit.di, fit.b))
    remaining = max(0.0, cum_end - cum_now)
    eur = produced_to_date + remaining
    eq = {
        "exponential": r"q = q_i e^{-D_i t}",
        "harmonic": r"q = \frac{q_i}{1 + D_i t}",
        "hyperbolic": r"q = \frac{q_i}{(1 + b D_i t)^{1/b}}",
    }[fit.model]
    return CalculationResult(
        name=f"Estimated ultimate recovery ({fit.model} decline)",
        equation_latex=eq + r",\qquad EUR = N_{p,\,to\,date} + \int_{t_{now}}^{t_{el}} q\,dt",
        inputs={
            "q_i": Quantity(fit.qi, rate_unit, "Fitted initial rate"),
            "D_i": Quantity(fit.annual_decline * 100, "%/yr", "Nominal decline"),
            "b": Quantity(fit.b, "-", "Arps exponent"),
            "q_el": Quantity(economic_limit, rate_unit, "Economic limit"),
            "Np": Quantity(produced_to_date, unit, "Produced to date"),
        },
        value=eur,
        unit=unit,
        steps=(
            f"Current fitted rate = {q_now:,.1f} {rate_unit}",
            f"Time to economic limit = {t_end / DAYS_PER_YEAR:,.1f} years from the fit start",
            f"Remaining = {remaining:,.0f} {unit}",
            f"EUR = {produced_to_date:,.0f} + {remaining:,.0f} = {eur:,.0f} {unit}",
        ),
        assumptions=(
            "Current operating conditions continue (no workovers, artificial lift "
            "or infill changes)",
            "Arps is empirical; b > 1 is not allowed here",
            "A forecast estimate, not booked reserves (see SPE-PRMS)",
        ),
        reference="Arps (1945); Ahmed (2019), Ch. 16",
        extra={
            "remaining": Quantity(remaining, unit, "Remaining recovery"),
            "t_el_years": Quantity(t_end / DAYS_PER_YEAR, "yr", "Years to economic limit"),
        },
    )
