"""Expose PETROAI calculators to Claude as tools, and run the tool-use loop.

Claude chooses the calculation and its inputs; PETROAI's validated functions produce the
numbers. Every number in the final answer is then checked against the question and the
tool results (see guardrails.py).
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Any

from petroai.ai.client import ClaudeClient
from petroai.ai.guardrails import collect_numbers, extract_numbers, unverified_numbers
from petroai.engineering.registry import BY_KEY, CALCULATORS, Calculator
from petroai.engineering.results import CalculationError, CalculationResult, Quantity
from petroai.units.conversions import CONVERTER_UNITS, convert_named

logger = logging.getLogger("petroai.ai.tools")
MAX_TOOL_ROUNDS = 6

TOOL_INSTRUCTIONS = """
## Calculations

You have tools that run PETROAI's validated petroleum engineering calculations.
- Every number in your answer must come from the user's question or from a tool result.
  Never do arithmetic yourself: no unit conversions, no ratios, no rounding to other units.
- Unit conversions (e.g. psi to MPa, ppg to kg/m3): call `convert_units`.
- Gradients or equivalent mud weight from a pressure and depth: call `pressure_gradient`.
- Tool inputs are in US field units (shown in each parameter description). If the user gives
  SI units, convert them with `convert_units` first.
- If a needed input is missing, ask for it or state the assumed value explicitly.
- If no tool covers the request, say PETROAI cannot compute it yet and explain the method
  qualitatively, without numbers.
- Quote results exactly as returned, with their units.
"""


def tool_schema(calc: Calculator) -> dict[str, Any]:
    props: dict[str, Any] = {}
    for p in calc.params:
        if p.choices:
            props[p.name] = {"type": "string", "enum": list(p.choices), "description": p.label}
            continue
        desc = f"{p.label} [{p.unit}]" + (f". {p.help}" if p.help else "")
        spec: dict[str, Any] = {"type": "number", "description": desc}
        if p.minimum is not None:
            spec["minimum"] = p.minimum
        if p.maximum is not None:
            spec["maximum"] = p.maximum
        props[p.name] = spec
    return {
        "name": calc.key,
        "description": f"{calc.name}. {calc.description}",
        "input_schema": {
            "type": "object",
            "properties": props,
            "required": [p.name for p in calc.params],
        },
    }


CONVERT_TOOL = "convert_units"


def convert_tool_schema() -> dict[str, Any]:
    labels = sorted({u for units in CONVERTER_UNITS.values() for u in units})
    return {
        "name": CONVERT_TOOL,
        "description": "Convert a value between units of the same quantity. Quantities and "
        "their units: " + "; ".join(f"{q}: {', '.join(u)}" for q, u in CONVERTER_UNITS.items()),
        "input_schema": {
            "type": "object",
            "properties": {
                "value": {"type": "number", "description": "Value to convert"},
                "quantity": {"type": "string", "enum": list(CONVERTER_UNITS)},
                "from_unit": {"type": "string", "enum": labels},
                "to_unit": {"type": "string", "enum": labels},
            },
            "required": ["value", "quantity", "from_unit", "to_unit"],
        },
    }


def conversion_result(value: float, quantity: str, src: str, dst: str) -> CalculationResult:
    if quantity not in CONVERTER_UNITS:
        raise CalculationError(f"Unknown quantity '{quantity}'.")
    units = CONVERTER_UNITS[quantity]
    if src not in units or dst not in units:
        raise CalculationError(f"For {quantity}, units must be one of: {', '.join(units)}.")
    out = convert_named(value, quantity, src, dst)
    return CalculationResult(
        name=f"Unit conversion ({quantity.lower()})",
        equation_latex=r"\text{unit conversion}",
        inputs={"value": Quantity(value, src, "Value")},
        value=out,
        unit=dst,
        steps=(f"{value:,.6g} {src} = {out:,.6g} {dst}",),
        reference="pint unit registry; oilfield barrel = 42 US gal",
    )


def all_tools() -> list[dict[str, Any]]:
    return [*(tool_schema(c) for c in CALCULATORS), convert_tool_schema()]


@dataclass
class ToolCall:
    name: str
    inputs: dict[str, Any]
    result: CalculationResult | None
    error: str | None


@dataclass
class ToolAnswer:
    text: str
    calls: list[ToolCall] = field(default_factory=list)
    unverified: list[float] = field(default_factory=list)


def execute(name: str, inputs: dict[str, Any]) -> ToolCall:
    if name == CONVERT_TOOL:
        try:
            result = conversion_result(
                float(inputs["value"]),
                str(inputs["quantity"]),
                str(inputs["from_unit"]),
                str(inputs["to_unit"]),
            )
            return ToolCall(name, inputs, result, None)
        except KeyError as exc:
            return ToolCall(name, inputs, None, f"Missing input: {exc}")
        except (CalculationError, ValueError, TypeError) as exc:
            return ToolCall(name, inputs, None, str(exc))
    calc = BY_KEY.get(name)
    if calc is None:
        return ToolCall(name, inputs, None, f"Unknown tool '{name}'.")
    try:
        args = {p.name: inputs[p.name] if p.choices else float(inputs[p.name]) for p in calc.params}
        return ToolCall(name, inputs, calc.run(**args), None)
    except KeyError as exc:
        return ToolCall(name, inputs, None, f"Missing input: {exc}")
    except (CalculationError, ValueError, TypeError) as exc:
        return ToolCall(name, inputs, None, str(exc))


def _block_to_api(block: Any) -> dict[str, Any]:
    kind = getattr(block, "type", "")
    if kind == "text":
        return {"type": "text", "text": block.text}
    if kind == "tool_use":
        return {"type": "tool_use", "id": block.id, "name": block.name, "input": block.input}
    return {"type": kind}


def answer_with_tools(
    client: ClaudeClient, question: str, system: str, history: list[dict[str, Any]] | None = None
) -> ToolAnswer:
    messages: list[dict[str, Any]] = [*(history or []), {"role": "user", "content": question}]
    calls: list[ToolCall] = []
    tools = all_tools()
    for _ in range(MAX_TOOL_ROUNDS):
        response = client.create(messages=messages, system=system + TOOL_INSTRUCTIONS, tools=tools)
        blocks = list(response.content)
        messages.append({"role": "assistant", "content": [_block_to_api(b) for b in blocks]})
        uses = [b for b in blocks if getattr(b, "type", "") == "tool_use"]
        if response.stop_reason != "tool_use" or not uses:
            text = "".join(b.text for b in blocks if getattr(b, "type", "") == "text")
            allowed = set(extract_numbers(question))
            for c in calls:
                allowed |= collect_numbers([c.inputs])
                if c.result is not None:
                    allowed |= collect_numbers([c.result.to_dict()])
            return ToolAnswer(text, calls, unverified_numbers(text, allowed))
        results = []
        for use in uses:
            call = execute(use.name, dict(use.input))
            calls.append(call)
            logger.info("Tool call %s -> %s", use.name, "ok" if call.error is None else "error")
            content = (
                json.dumps(call.result.to_dict(), default=str)
                if call.result
                else json.dumps({"error": call.error})
            )
            results.append(
                {
                    "type": "tool_result",
                    "tool_use_id": use.id,
                    "content": content,
                    "is_error": call.error is not None,
                }
            )
        messages.append({"role": "user", "content": results})
    return ToolAnswer(
        "Stopped: too many calculation steps were requested. Please split the "
        "question into smaller parts.",
        calls,
        [],
    )
