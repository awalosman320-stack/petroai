"""Phase 10 tests: calculator registry, unit conversion, Claude tool use and number guardrail."""

from __future__ import annotations

import inspect
import json
from types import SimpleNamespace
from typing import Any

import pytest

from petroai.ai.client import ClaudeClient
from petroai.ai.guardrails import extract_numbers, unverified_numbers
from petroai.ai.tools import all_tools, answer_with_tools, execute, tool_schema
from petroai.config.settings import Settings
from petroai.engineering.registry import BY_KEY, CALCULATORS, search
from petroai.units.conversions import (
    CONVERTER_UNITS,
    UNIT_PAIRS,
    convert,
    convert_named,
    field_to_si,
    si_to_field,
)

# --- Registry ------------------------------------------------------------------------------


@pytest.mark.parametrize("calc", CALCULATORS, ids=[c.key for c in CALCULATORS])
def test_params_match_function_signature(calc) -> None:  # type: ignore[no-untyped-def]
    sig = inspect.signature(calc.function).parameters
    names = {p.name for p in calc.params}
    required = {n for n, p in sig.items() if p.default is inspect.Parameter.empty}
    assert names <= set(sig) and required <= names


@pytest.mark.parametrize("calc", CALCULATORS, ids=[c.key for c in CALCULATORS])
def test_si_mode_gives_the_same_answer(calc) -> None:  # type: ignore[no-untyped-def]
    field = calc.run(**calc.defaults())
    si_inputs = {
        p.name: p.choices[0] if p.choices else field_to_si(p.default, p.unit) for p in calc.params
    }
    result, value_si, _ = calc.run_si(**si_inputs)
    assert result.value == pytest.approx(field.value, rel=1e-9)
    assert si_to_field(value_si, calc.result_unit) == pytest.approx(field.value, rel=1e-9)


def test_registry_keys_are_valid_tool_names() -> None:
    import re

    assert len(BY_KEY) == len(CALCULATORS)
    assert all(re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", c.key) for c in CALCULATORS)


def test_search() -> None:
    assert [c.key for c in search("hydrostatic")] == ["hydrostatic_pressure"]
    assert {c.key for c in search("", "Production")} == {"ipr"}
    assert "radial_pss" in {c.key for c in search("productivity")}


# --- Units ---------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "src", "dst", "expected"),
    [
        (1, "stb/day", "m**3/day", 0.158987),  # oilfield barrel, NOT pint's 'bbl'
        (1, "ppg", "kg/m**3", 119.826),
        (1, "psi", "kPa", 6.894757),
        (1000, "ft", "m", 304.8),
        (212, "degF", "degC", 100.0),
        (1, "scf/stb", "m**3/m**3", 0.178108),
        (1, "millidarcy", "m**2", 9.869233e-16),
        (1, "mmscf/day", "thousand_m3/day", 28.316847),
        (1, "psi/ft", "kPa/m", 22.620594),
    ],
)
def test_conversion_factors(value: float, src: str, dst: str, expected: float) -> None:
    assert convert(value, src, dst) == pytest.approx(expected, rel=1e-5)


@pytest.mark.parametrize("field_unit", list(UNIT_PAIRS))
def test_unit_pairs_round_trip(field_unit: str) -> None:
    assert si_to_field(field_to_si(123.456, field_unit), field_unit) == pytest.approx(123.456)


def test_every_converter_pair_works() -> None:
    for quantity, units in CONVERTER_UNITS.items():
        labels = list(units)
        for a in labels:
            back = convert_named(convert_named(7.5, quantity, a, labels[0]), quantity, labels[0], a)
            assert back == pytest.approx(7.5), (quantity, a)


# --- Tools ---------------------------------------------------------------------------------


def test_tool_schemas() -> None:
    tools = all_tools()
    assert len(tools) == len(CALCULATORS) + 1  # plus convert_units
    schema = tool_schema(BY_KEY["hydrostatic_pressure"])
    props = schema["input_schema"]["properties"]
    assert "[ppg]" in props["mud_weight_ppg"]["description"]
    assert schema["input_schema"]["required"] == ["mud_weight_ppg", "tvd_ft"]
    assert tool_schema(BY_KEY["eaton"])["input_schema"]["properties"]["method"]["enum"]


def test_execute_runs_validated_function_and_reports_errors() -> None:
    ok = execute("hydrostatic_pressure", {"mud_weight_ppg": 10, "tvd_ft": 10_000})
    assert ok.result is not None and ok.result.value == pytest.approx(5200)
    assert execute("hydrostatic_pressure", {"mud_weight_ppg": 10}).error
    assert execute("hydrostatic_pressure", {"mud_weight_ppg": -1, "tvd_ft": 1}).error
    assert execute("nonexistent", {}).error


class ToolFake:
    """Scripted Messages API: first asks for a tool, then answers with given text."""

    def __init__(self, final_text: str) -> None:
        self.final_text = final_text
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> SimpleNamespace:
        self.calls.append(kwargs)
        usage = SimpleNamespace(input_tokens=10, output_tokens=5)
        if len(self.calls) == 1:
            use = SimpleNamespace(
                type="tool_use",
                id="tu_1",
                name="hydrostatic_pressure",
                input={"mud_weight_ppg": 12.5, "tvd_ft": 9_800},
            )
            return SimpleNamespace(content=[use], stop_reason="tool_use", model="fake", usage=usage)
        text = SimpleNamespace(type="text", text=self.final_text)
        return SimpleNamespace(content=[text], stop_reason="end_turn", model="fake", usage=usage)


def client_with(fake: ToolFake) -> ClaudeClient:
    return ClaudeClient(
        Settings(_env_file=None, ANTHROPIC_API_KEY="sk-ant-x"), SimpleNamespace(messages=fake)
    )


def test_tool_loop_uses_validated_result() -> None:
    fake = ToolFake("At 9,800 ft with 12.5 ppg mud the hydrostatic pressure is 6,370 psi.")
    answer = answer_with_tools(client_with(fake), "Hydrostatic at 9800 ft, 12.5 ppg?", "sys")
    assert len(answer.calls) == 1 and answer.calls[0].result is not None
    assert answer.calls[0].result.value == pytest.approx(0.052 * 12.5 * 9800)
    assert answer.unverified == []
    tool_msg = next(
        m
        for m in fake.calls[1]["messages"]
        if m["role"] == "user" and isinstance(m["content"], list)
    )
    tool_result = tool_msg["content"][0]
    assert tool_result["type"] == "tool_result" and tool_result["tool_use_id"] == "tu_1"
    assert json.loads(tool_result["content"])["value"] == pytest.approx(6370.0)
    assert "tools" in fake.calls[0] and "validated" in fake.calls[0]["system"]


def test_invented_number_is_flagged() -> None:
    fake = ToolFake("The pressure is 6,370 psi, and the fracture gradient is 0.83 psi/ft.")
    answer = answer_with_tools(client_with(fake), "Hydrostatic at 9800 ft, 12.5 ppg?", "sys")
    assert answer.unverified == [0.83]


# --- Guardrail details ----------------------------------------------------------------------


def test_extract_numbers_handles_commas_and_exponents() -> None:
    assert extract_numbers("q = 1,067.07 STB/d, ct 1.2e-5, S -3") == [1067.07, 1.2e-05, -3.0]


def test_rounding_and_percentages_are_accepted() -> None:
    allowed = {3683.0993, 0.2512}
    assert unverified_numbers("p = 3,683 psi (about 3683.1), Sw 25.1 %", allowed) == []
    assert unverified_numbers("p = 3,700 psi", allowed) == [3700.0]


def test_conversion_tool_replaces_mental_arithmetic() -> None:
    tools = {t["name"]: t for t in all_tools()}
    assert "convert_units" in tools and len(tools) == len(CALCULATORS) + 1
    call = execute(
        "convert_units",
        {"value": 6370, "quantity": "Pressure", "from_unit": "psi", "to_unit": "MPa"},
    )
    assert call.result is not None and call.result.value == pytest.approx(43.9196, rel=1e-5)
    bad = execute(
        "convert_units", {"value": 1, "quantity": "Pressure", "from_unit": "psi", "to_unit": "m"}
    )
    assert bad.error and "must be one of" in bad.error


def test_self_computed_numbers_are_flagged_but_tool_numbers_pass() -> None:
    allowed_after_tools = {6370.0, 43.9196, 0.65, 12.5, 9800.0}
    text = "6,370 psi (43.9 MPa), gradient 0.65 psi/ft"
    assert unverified_numbers(text, {6370.0, 12.5, 9800.0}) == [0.65, 43.9]
    assert unverified_numbers(text, allowed_after_tools) == []


def test_latex_thousands_separators_are_not_split() -> None:
    # Claude writes LaTeX like 9{,}800 and 6{,}370; these must read as 9800 and 6370
    text = r"$P_h = 0.052 \times 12.5 \times 9{,}800 = 6{,}370$ psi, or 6\,370 psi"
    assert extract_numbers(text) == [0.052, 12.5, 9800.0, 6370.0, 6370.0]
    assert unverified_numbers(text, {0.052, 12.5, 9800.0, 6370.0}) == []
