"""Unit conversions for PETROAI (pint-based).

Calculations use the published US field-unit equations. In SI mode, inputs are converted
to field units before the calculation and the result is converted back.

Note: in pint, ``bbl`` is a 31.5-gallon barrel (0.119 m3). The oilfield barrel is
``oil_barrel`` (42 US gal = 0.158987 m3); PETROAI always uses the oilfield barrel.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache

import pint

PPG_PER_LB_FT3 = 1 / 7.480519  # 1 ft3 = 7.480519 US gal
PPG_PER_SG = 8.345404  # density of fresh water at 60 F, lb/gal


@lru_cache(maxsize=1)
def ureg() -> pint.UnitRegistry:
    reg = pint.UnitRegistry()
    reg.define("ppg = pound / gallon")
    reg.define("stb = oil_barrel")
    reg.define("scf = foot ** 3")
    reg.define("mscf = 1000 * scf")
    reg.define("sm3 = meter ** 3")
    reg.define("mmscf = 1000 * mscf")
    reg.define("thousand_m3 = 1000 * meter ** 3")
    reg.define("klbf = 1000 * lbf")
    reg.define("tonne_force = 1000 * kilogram_force")
    reg.define("kkgf = 1000 * kilogram_force")  # WITSML mnemonic unit (Volve hook load, WOB)
    return reg


_UNIT_WORDS = {
    "m3": "meter**3",
    "cm3": "centimeter**3",
    "ft3": "foot**3",
    "dega": "degree",
    "l/min": "liter/minute",
    "lpm": "liter/minute",
    "gpm": "gallon/minute",
    "m/h": "meter/hour",
    "ft/hr": "foot/hour",
    "ft/h": "foot/hour",
    "bbl": "oil_barrel",  # pint's own "bbl" is 31.5 gal; oilfield barrels are 42 gal
}


def normalise_unit(unit: str) -> str:
    """Rewrite common log-header unit spellings into pint syntax (e.g. kN.m -> kN*m)."""
    u = unit.strip()
    low = u.lower()
    if low in _UNIT_WORDS:
        return _UNIT_WORDS[low]
    u = re.sub(r"(?<=[A-Za-z])\.(?=[A-Za-z])", "*", u)  # kN.m -> kN*m
    u = re.sub(r"(?<=[A-Za-z])([23])\b", r"**\1", u)  # m3 -> m**3
    return u


def conversion_factor(from_unit: str, to_unit: str) -> float | None:
    """Multiplicative factor between two units, or None if pint cannot convert them."""
    try:
        q = ureg().Quantity(1.0, normalise_unit(from_unit)).to(normalise_unit(to_unit))
    except Exception:  # noqa: BLE001 - any parse/dimension error means "not convertible"
        return None
    return float(q.magnitude)


def convert(value: float, from_unit: str, to_unit: str) -> float:
    """Convert a number between pint-understood units (offset units such as degF allowed)."""
    return float(ureg().Quantity(value, from_unit).to(to_unit).magnitude)


def density_to_ppg(value: float, unit: str) -> float:
    """Convert mud density in ppg, lb/ft3 or sg (specific gravity) to ppg."""
    unit = unit.strip().lower()
    if unit in ("ppg", "lb/gal"):
        return value
    if unit in ("lb/ft3", "pcf", "lb/ft^3"):
        return value * PPG_PER_LB_FT3
    if unit in ("sg", "g/cc", "g/cm3", "g/ml", "kg/l"):
        return value * PPG_PER_SG
    raise ValueError(f"Unsupported density unit: {unit}")


@dataclass(frozen=True)
class UnitPair:
    field_label: str
    si_label: str
    field_expr: str  # pint expression
    si_expr: str


# Field unit label (as used by the calculators) -> SI display unit.
# Units not listed (md, cP, fraction, rpm, hr, g/cm3, dimensionless, ...) are the same in both.
UNIT_PAIRS: dict[str, UnitPair] = {
    p.field_label: p
    for p in (
        UnitPair("psi", "kPa", "psi", "kPa"),
        UnitPair("ft", "m", "ft", "m"),
        UnitPair("in", "mm", "inch", "mm"),
        UnitPair("ppg", "kg/m3", "ppg", "kg/m**3"),
        UnitPair("lbf", "kN", "lbf", "kN"),
        UnitPair("ft*lbf", "N*m", "ft*lbf", "N*m"),
        UnitPair("ft/hr", "m/h", "ft/hr", "m/hr"),
        UnitPair("STB/d", "m3/d", "stb/day", "m**3/day"),
        UnitPair("STB", "m3", "stb", "m**3"),
        UnitPair("acres", "ha", "acre", "hectare"),
        UnitPair("ft2", "m2", "ft**2", "m**2"),
        UnitPair("1/psi", "1/kPa", "1/psi", "1/kPa"),
        UnitPair("scf/STB", "m3/m3", "scf/stb", "m**3/m**3"),
        UnitPair("deg F", "deg C", "degF", "degC"),
        UnitPair("psia", "kPa(a)", "psi", "kPa"),
        UnitPair("ft3/scf", "m3/m3", "ft**3/scf", "m**3/m**3"),
        UnitPair("psi/ft", "kPa/m", "psi/ft", "kPa/m"),
        UnitPair("STB/d/psi", "m3/d/kPa", "stb/day/psi", "m**3/day/kPa"),
    )
}


def si_label(field_unit: str) -> str:
    pair = UNIT_PAIRS.get(field_unit)
    return pair.si_label if pair else field_unit


def field_to_si(value: float, field_unit: str) -> float:
    pair = UNIT_PAIRS.get(field_unit)
    return value if pair is None else convert(value, pair.field_expr, pair.si_expr)


def si_to_field(value: float, field_unit: str) -> float:
    pair = UNIT_PAIRS.get(field_unit)
    return value if pair is None else convert(value, pair.si_expr, pair.field_expr)


# Free-form converter: quantity -> {label: pint expression}
CONVERTER_UNITS: dict[str, dict[str, str]] = {
    "Pressure": {"psi": "psi", "kPa": "kPa", "MPa": "MPa", "bar": "bar", "atm": "atm"},
    "Length / depth": {"ft": "ft", "m": "m", "in": "inch", "mm": "mm", "km": "km", "mile": "mile"},
    "Mud density": {
        "ppg": "ppg",
        "lb/ft3": "lb/ft**3",
        "kg/m3": "kg/m**3",
        "g/cm3 (sg)": "g/cm**3",
    },
    "Liquid rate": {
        "STB/d (bbl/d)": "stb/day",
        "m3/d": "m**3/day",
        "L/s": "L/s",
        "gal/min (gpm)": "gallon/minute",
        "m3/min": "m**3/minute",
    },
    "Gas rate": {
        "Mscf/d": "mscf/day",
        "MMscf/d": "mmscf/day",
        "scf/d": "scf/day",
        "m3/d": "m**3/day",
        "thousand m3/d": "thousand_m3/day",
    },
    "Volume": {
        "bbl (oil, 42 gal)": "stb",
        "m3": "m**3",
        "ft3": "ft**3",
        "US gal": "gallon",
        "L": "L",
    },
    "Permeability": {"md": "millidarcy", "darcy": "darcy", "m2": "m**2", "um2": "um**2"},
    "Viscosity": {"cP": "centipoise", "mPa.s": "mPa*s", "Pa.s": "Pa*s"},
    "Temperature": {"deg F": "degF", "deg C": "degC", "K": "kelvin", "deg R": "degR"},
    "Compressibility": {"1/psi": "1/psi", "1/kPa": "1/kPa", "1/bar": "1/bar", "1/MPa": "1/MPa"},
    "Gas-oil ratio": {"scf/STB": "scf/stb", "m3/m3": "m**3/m**3"},
    "Pressure gradient": {"psi/ft": "psi/ft", "kPa/m": "kPa/m", "bar/m": "bar/m"},
    "Force / weight": {"lbf": "lbf", "klbf": "klbf", "kN": "kN", "tonne-force": "tonne_force"},
    "Torque": {"ft*lbf": "ft*lbf", "N*m": "N*m", "kN*m": "kN*m"},
}


def convert_named(value: float, quantity: str, from_label: str, to_label: str) -> float:
    units = CONVERTER_UNITS[quantity]
    return convert(value, units[from_label], units[to_label])
