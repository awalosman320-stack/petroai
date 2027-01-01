"""Turn computed analysis results into compact text for Claude.

Claude receives facts computed by PETROAI, never raw data to calculate with.
"""

from __future__ import annotations

from petroai.analytics.drilling_analysis import DrillingAnalysis

LABELS = {
    "measured_depth": "Well depth",
    "bit_depth": "Bit depth",
    "bit_tvd": "Bit TVD",
    "rop": "ROP",
    "wob": "WOB",
    "rpm": "RPM",
    "torque": "Torque",
    "hook_load": "Hook load",
    "bit_size": "Bit size",
    "mud_density": "Mud density",
    "flow_in": "Flow in",
    "flow_out": "Flow out",
    "spp": "Standpipe/drill pipe pressure",
    "pit_gain": "Pit gain",
    "pit_volume": "Pit volume",
    "bottomhole_pressure": "Wellbore pressure",
    "formation_pressure": "Formation pressure",
    "casing_pressure": "Casing pressure",
    "flow_excess_pct": "Flow-out excess",
    "overbalance_psi": "Overbalance (BHP - FP)",
    "hydrostatic_psi": "Hydrostatic pressure",
    "ecd_ppg": "ECD from BHP",
    "mse_psi": "MSE",
    "d_exponent": "d-exponent",
}


def _fmt(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"{value:,.2f}" if abs(value) < 1e5 else f"{value:,.0f}"


def drilling_context(
    analysis: DrillingAnalysis, dataset_name: str, simulator_note: str | None = None
) -> str:
    d = analysis.data
    lines = [f"# Drilling analysis: {dataset_name}", f"Rows analysed: {len(d):,}"]
    depth = analysis.depth_column
    if depth:
        lines.append(
            f"Depth range ({LABELS[depth]}): {_fmt(d[depth].min())} to "
            f"{_fmt(d[depth].max())} {analysis.units.get(depth, '')}"
        )
    if simulator_note:
        lines.append(f"Data source note: {simulator_note}")

    lines.append("\n## Parameters (median, min, max)")
    for col in d.columns:
        series = d[col].dropna()
        if series.empty:
            continue
        unit = analysis.units.get(col, "")
        source = analysis.unit_sources.get(col)
        tag = f" [unit {source}]" if source in ("assumed default", "unknown") else ""
        lines.append(
            f"- {LABELS.get(col, col)}: median {_fmt(series.median())}, min "
            f"{_fmt(series.min())}, max {_fmt(series.max())} {unit}{tag}"
        )

    lines.append("\n## Analyses")
    for cap in analysis.capabilities:
        lines.append(f"- {cap.name}: {'run' if cap.available else 'NOT run (' + cap.reason + ')'}")

    t = analysis.thresholds
    lines.append(
        f"\n## Detection rules\nBaseline = rolling median of the previous "
        f"{t.baseline_rows} rows; minimum duration {t.min_rows} rows; ROP break "
        f">= {t.rop_break_ratio} x baseline; flow excess >= {t.flow_excess_pct} "
        f"points; pit gain >= {t.pit_gain_bbl}; SPP drop >= {t.spp_drop_pct}%."
    )

    lines.append("\n## Indicator events")
    if not analysis.events:
        lines.append("- None detected.")
    for e in analysis.events:
        lines.append(
            f"- {e.title}: rows {e.start_row}-{e.end_row} ({e.n_rows} rows), depth "
            f"{_fmt(e.start_depth)}-{_fmt(e.end_depth)}; {e.peak_label}"
        )

    lines.append("\n## Combined alerts")
    if not analysis.alerts:
        lines.append("- None.")
    for a in analysis.alerts:
        lines.append(f"- [{a.level}] from row {a.start_row}: {a.message}")
    for note in analysis.notes:
        lines.append(f"\nNote: {note}")
    return "\n".join(lines)
