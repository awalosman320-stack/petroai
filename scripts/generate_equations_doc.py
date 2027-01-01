"""Write docs/equations.md from the calculator registry (run after adding a calculator).

python scripts/generate_equations_doc.py
"""

from __future__ import annotations

from pathlib import Path

from petroai.engineering.registry import CALCULATORS, CATEGORIES

OUT = Path(__file__).resolve().parents[1] / "docs" / "equations.md"


def main() -> None:
    lines = [
        "# PETROAI equations reference",
        "",
        "Generated from the calculator registry - do not edit by hand. Every equation is "
        "implemented as a tested Python function (see `tests/validation`).",
        "",
    ]
    for category in CATEGORIES:
        lines += [f"## {category}", ""]
        for calc in (c for c in CALCULATORS if c.category == category):
            result = calc.run(**calc.defaults())
            lines += [
                f"### {calc.name}",
                "",
                calc.description,
                "",
                f"$$ {result.equation_latex} $$",
                "",
                "| Input | Symbol | Unit (field) | Valid range |",
                "| --- | --- | --- | --- |",
            ]
            for p in calc.params:
                rng = (
                    "choice: " + ", ".join(p.choices)
                    if p.choices
                    else f"{p.minimum if p.minimum is not None else '-'} to "
                    f"{p.maximum if p.maximum is not None else '-'}"
                )
                lines.append(f"| {p.label} | `{p.name}` | {p.unit or '-'} | {rng} |")
            lines += ["", f"**Result unit:** {calc.result_unit}", ""]
            if result.assumptions:
                lines += ["**Assumptions:** " + "; ".join(result.assumptions), ""]
            lines += [f"**Reference:** {result.reference}", ""]
    OUT.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {OUT} ({len(CALCULATORS)} calculators)")


if __name__ == "__main__":
    main()
