"""Standard result object for every engineering calculation.

The UI, reports and Claude all read the same object, so the equation, inputs,
steps and units shown to the user always match the number that was computed.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass(frozen=True)
class Quantity:
    value: float
    unit: str
    label: str = ""


@dataclass(frozen=True)
class CalculationResult:
    name: str
    equation_latex: str
    inputs: dict[str, Quantity]
    value: float
    unit: str
    steps: tuple[str, ...] = ()
    assumptions: tuple[str, ...] = ()
    reference: str = ""
    extra: dict[str, Quantity] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        return asdict(self)

    def summary(self) -> str:
        return f"{self.name} = {self.value:,.4g} {self.unit}"


class CalculationError(ValueError):
    """Inputs are outside the valid domain of the equation."""


def require_positive(**values: float) -> None:
    for name, value in values.items():
        if not value > 0:
            raise CalculationError(f"{name} must be greater than zero (got {value}).")


def require_non_negative(**values: float) -> None:
    for name, value in values.items():
        if value < 0:
            raise CalculationError(f"{name} cannot be negative (got {value}).")
