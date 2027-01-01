"""Clearly labelled SYNTHETIC example data for trying the production module.

The numbers are generated from Arps declines plus noise and planted events. They are
not field data and must not be presented as such.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from petroai.engineering.production.decline import arps_rate

SYNTHETIC_PRODUCTION_NAME = "SYNTHETIC_example_production.csv"


def synthetic_production(seed: int = 11) -> pd.DataFrame:
    """Monthly rates for three wells with planted, documented events.

    A-1: hyperbolic decline; water breakthrough in month 24; GOR rises after month 30
         (pressure below bubble point); shut in months 40-41.
    A-2: exponential decline; workover in month 40 restores about 35 % of rate.
    A-3: starts June 2020; steep hyperbolic decline; water from the start, rising.
    """
    rng = np.random.default_rng(seed)
    rows = []
    months = pd.date_range("2019-01-01", "2024-12-01", freq="MS")
    for well in ("A-1", "A-2", "A-3"):
        start = 0 if well != "A-3" else 17
        for i, date in enumerate(months):
            if i < start:
                continue
            k = i - start
            t = k * 30.44
            noise = rng.normal(1.0, 0.04)
            if well == "A-1":
                oil = arps_rate(t, 1200, 0.0018, 0.6)[()] * noise
                wc = 0.0 if k < 24 else min(0.6, 0.02 + 0.025 * (k - 24))
                gor = 650 if k < 30 else 650 + 35 * (k - 30)
                if k in (40, 41):
                    oil = 0.0
            elif well == "A-2":
                oil = arps_rate(t, 800, 0.0010, 0.0)[()] * noise
                if k >= 40:
                    oil *= 1.35 * np.exp(-0.0006 * (t - 40 * 30.44))
                wc = 0.05 + 0.002 * k
                gor = 700 + 2 * k
            else:
                oil = arps_rate(t, 1500, 0.004, 0.9)[()] * noise
                wc = min(0.8, 0.10 + 0.012 * k)
                gor = 600 + 5 * k
            water = oil * wc / (1 - wc) if oil > 0 else 0.0
            rows.append(
                {
                    "Date": date.date().isoformat(),
                    "Well": well,
                    "Oil (STB/d)": round(oil, 1),
                    "Gas (Mscf/d)": round(oil * gor / 1000 * rng.normal(1, 0.03), 2),
                    "Water (STB/d)": round(water, 1),
                }
            )
    return pd.DataFrame(rows)
