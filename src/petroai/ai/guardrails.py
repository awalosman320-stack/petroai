"""Check that numbers in Claude's answer come from the user or from PETROAI's tools."""

from __future__ import annotations

import re
from collections.abc import Iterable

_NUMBER = re.compile(
    r"(?<![A-Za-z_])[-+]?\d{1,3}(?:,\d{3})+(?:\.\d+)?|[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?"
)
ALWAYS_ALLOWED = {0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 100.0}


# LaTeX / typographic thousands separators: 9{,}800  6\,370  6\ 370  6 370 (thin space)
_THOUSANDS = re.compile(r"(?<=\d)(?:\{,\}|\\,|\\ |\u2009|\u202f)(?=\d{3}(?!\d))")


def normalise(text: str) -> str:
    """Rewrite LaTeX and typographic thousands separators as plain commas."""
    return _THOUSANDS.sub(",", text)


def extract_numbers(text: str) -> list[float]:
    text = normalise(text)
    found = []
    for match in _NUMBER.findall(text):
        try:
            found.append(float(match.replace(",", "")))
        except ValueError:
            continue
    return found


def collect_numbers(values: Iterable[object]) -> set[float]:
    """All numbers inside nested dicts/lists/strings (tool inputs and outputs)."""
    out: set[float] = set()
    stack = list(values)
    while stack:
        item = stack.pop()
        if isinstance(item, bool):
            continue
        if isinstance(item, int | float):
            out.add(float(item))
        elif isinstance(item, str):
            out.update(extract_numbers(item))
        elif isinstance(item, dict):
            stack.extend(item.values())
        elif isinstance(item, list | tuple | set):
            stack.extend(item)
    return out


def _matches(value: float, allowed: set[float], rel: float) -> bool:
    if abs(value) in ALWAYS_ALLOWED or value in ALWAYS_ALLOWED:
        return True
    for a in allowed:
        if a == 0:
            continue
        # allow rounding: 3,683.1 vs 3683.0993 ; percentages of fractions (25 vs 0.25)
        for candidate in (a, a * 100, -a):
            if abs(value - candidate) <= max(rel * abs(candidate), 0.51 * 10 ** _decimals(value)):
                return True
    return False


def _decimals(value: float) -> int:
    """Negative number of decimals written, for rounding tolerance (e.g. 3683.1 -> -1)."""
    text = f"{value:.10g}"
    if "e" in text or "." not in text:
        return 0
    return -len(text.split(".")[1])


def unverified_numbers(answer: str, allowed: set[float], rel: float = 0.0015) -> list[float]:
    """Numbers in the answer not traceable to the question or tool results."""
    return sorted({v for v in extract_numbers(answer) if not _matches(v, allowed, rel)})
