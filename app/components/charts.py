"""Plotly figure builders shared by the engineering pages.

Design rules (see docs): one y-axis per track (never dual-axis), thin 2 px lines,
neutral line colour with categorical colours reserved for event identity in a fixed
order, recessive grid, unified hover, events also listed in a table.
"""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Reference categorical palette, light mode, fixed order (validated adjacent-pair set).
CATEGORICAL = (
    "#257de0",
    "#f47230",
    "#00b894",
    "#f2a600",
    "#ee7fac",
    "#008a17",
    "#6a4ce2",
    "#ec4647",
)
INK = "#191919"
INK_2 = "#666666"
GRID = "#e6e6e6"
LINE = "#3d4a57"
DIVERGING = [[0.0, "#257de0"], [0.5, "#f0f0f0"], [1.0, "#ec4647"]]

EVENT_COLOURS = {
    "drilling_break": CATEGORICAL[0],
    "flow_excess": CATEGORICAL[1],
    "pit_gain": CATEGORICAL[2],
    "spp_drop": CATEGORICAL[3],
    "underbalance": CATEGORICAL[4],
}
MAX_POINTS = 20_000


def _thin(df: pd.DataFrame) -> pd.DataFrame:
    step = max(1, len(df) // MAX_POINTS)
    return df.iloc[::step]


def _base_layout(fig: go.Figure, height: int) -> go.Figure:
    fig.update_layout(
        height=height,
        margin={"l": 70, "r": 20, "t": 30, "b": 40},
        plot_bgcolor="white",
        paper_bgcolor="white",
        hovermode="x unified",
        font={"color": INK, "size": 12},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.01, "x": 0},
    )
    fig.update_xaxes(
        showgrid=True, gridcolor=GRID, zeroline=False, linecolor=GRID, tickfont={"color": INK_2}
    )
    fig.update_yaxes(
        showgrid=True, gridcolor=GRID, zeroline=False, linecolor=GRID, tickfont={"color": INK_2}
    )
    return fig


SHORT_LABELS = {
    "spp": "SPP",
    "overbalance_psi": "Overbalance",
    "flow_excess_pct": "Flow-out excess",
    "bottomhole_pressure": "BHP",
    "formation_pressure": "Formation P",
    "hydrostatic_psi": "Hydrostatic P",
    "mud_density": "Mud density",
    "hook_load": "Hook load",
    "ecd_ppg": "ECD",
    "pit_volume": "Pit volume",
    "measured_depth": "Depth",
    "bit_depth": "Bit depth",
}


def tracks_figure(
    data: pd.DataFrame,
    tracks: list[str],
    labels: dict[str, str],
    units: dict[str, str],
    events: list[tuple[str, str, int, int]] | None = None,
    marker_row: int | None = None,
    marker_label: str = "",
) -> go.Figure:
    """Stacked tracks against row order (time order).

    A lane strip on top shows each indicator type in its own labelled row, so
    overlapping events never blend. events: (kind, title, start_row, end_row).
    marker_row draws one dashed line across all tracks (e.g. possible influx onset).
    """
    plot = _thin(data)
    events = events or []
    kinds = list(dict.fromkeys(title for _, title, _, _ in events))
    strip = bool(kinds)
    n_rows = len(tracks) + (1 if strip else 0)
    strip_height = 0.06 + 0.035 * len(kinds)
    heights = ([strip_height] if strip else []) + [
        (1 - (strip_height if strip else 0)) / len(tracks)
    ] * len(tracks)
    fig = make_subplots(
        rows=n_rows, cols=1, shared_xaxes=True, vertical_spacing=0.02, row_heights=heights
    )
    if strip:
        for kind, title, start, end in events:
            colour = EVENT_COLOURS.get(kind, CATEGORICAL[5])
            fig.add_trace(
                go.Scatter(
                    x=[start, end],
                    y=[title, title],
                    mode="lines",
                    line={"color": colour, "width": 12},
                    showlegend=False,
                    hovertemplate=f"{title}: rows {start}-{end}<extra></extra>",
                ),
                row=1,
                col=1,
            )
        fig.update_yaxes(
            categoryorder="array",
            categoryarray=kinds[::-1],
            showgrid=False,
            tickfont={"size": 11, "color": INK},
            row=1,
            col=1,
        )
    first = 2 if strip else 1
    for i, col in enumerate(tracks, start=first):
        unit = units.get(col, "")
        name = SHORT_LABELS.get(col, labels.get(col, col))
        fig.add_trace(
            go.Scatter(
                x=plot.index,
                y=plot[col],
                mode="lines",
                name=name,
                line={"color": LINE, "width": 2},
                showlegend=False,
                hovertemplate=f"%{{y:,.3f}} {unit}<extra>{name}</extra>",
            ),
            row=i,
            col=1,
        )
        fig.update_yaxes(
            title_text=f"{name}<br>({unit})" if unit else name,
            title_font={"size": 11},
            row=i,
            col=1,
        )
    if marker_row is not None:
        fig.add_vline(x=marker_row, line={"color": CATEGORICAL[7], "width": 1.5, "dash": "dash"})
        fig.add_annotation(
            x=marker_row,
            y=1.0,
            yref="paper",
            text=marker_label,
            showarrow=False,
            xanchor="left",
            yanchor="bottom",
            font={"color": INK, "size": 11},
        )
    fig.update_xaxes(title_text="Row (time order)", row=n_rows, col=1)
    fig = _base_layout(fig, height=max(360, 140 * len(tracks) + 30 * len(kinds) + 60))
    fig.update_layout(margin={"l": 210 if strip else 80, "r": 20, "t": 40, "b": 40})
    return fig


def depth_figure(
    data: pd.DataFrame,
    depth_col: str,
    tracks: list[str],
    labels: dict[str, str],
    units: dict[str, str],
) -> go.Figure:
    """Classic depth log: parameters side by side, depth increasing downwards."""
    plot = _thin(data)
    fig = make_subplots(rows=1, cols=len(tracks), shared_yaxes=True, horizontal_spacing=0.02)
    for i, col in enumerate(tracks, start=1):
        unit = units.get(col, "")
        fig.add_trace(
            go.Scatter(
                x=plot[col],
                y=plot[depth_col],
                mode="lines",
                line={"color": LINE, "width": 2},
                showlegend=False,
                name=labels.get(col, col),
                hovertemplate=f"%{{x:,.3f}} {unit} at %{{y:,.2f}}"
                f"<extra>{labels.get(col, col)}</extra>",
            ),
            row=1,
            col=i,
        )
        fig.update_xaxes(
            title_text=f"{labels.get(col, col)} ({unit})" if unit else labels.get(col, col),
            title_font={"size": 11},
            side="top",
            row=1,
            col=i,
        )
    fig.update_yaxes(
        autorange="reversed",
        row=1,
        col=1,
        title_text=f"{labels.get(depth_col, depth_col)} ({units.get(depth_col, '')})",
    )
    fig = _base_layout(fig, height=620)
    fig.update_layout(hovermode="closest")
    return fig


def correlation_figure(corr: pd.DataFrame, labels: dict[str, str]) -> go.Figure:
    names = [labels.get(c, c) for c in corr.columns]
    fig = go.Figure(
        go.Heatmap(
            z=corr.to_numpy(),
            x=names,
            y=names,
            zmin=-1,
            zmax=1,
            colorscale=DIVERGING,
            text=corr.round(2).to_numpy(),
            texttemplate="%{text}",
            textfont={"size": 10},
            hovertemplate="%{y} vs %{x}: %{z:.2f}<extra></extra>",
            xgap=2,
            ygap=2,
            colorbar={"title": "Spearman r"},
        )
    )
    fig = _base_layout(fig, height=max(380, 34 * len(names) + 120))
    fig.update_layout(hovermode="closest")
    fig.update_xaxes(showgrid=False, tickangle=-40)
    fig.update_yaxes(showgrid=False, autorange="reversed")
    return fig


def pressure_depth_figure(
    profile_data: pd.DataFrame, zones: list[tuple[str, float, float]], depth_label: str
) -> go.Figure:
    """Pressures (one shared psi axis) against depth increasing downwards.

    zones: (classification, top_depth, base_depth) shaded as labelled bands.
    """
    plot = _thin(profile_data)
    fig = go.Figure()
    series = [
        ("formation_pressure", "Formation pressure", CATEGORICAL[0], "solid"),
        ("bottomhole_pressure", "Wellbore (BHP)", CATEGORICAL[1], "solid"),
        ("hydrostatic_psi", "Mud hydrostatic", CATEGORICAL[2], "solid"),
        ("normal_pressure", "Normal pressure trend", INK_2, "dash"),
    ]
    for col, name, colour, dash in series:
        if col in plot:
            fig.add_trace(
                go.Scatter(
                    x=plot[col],
                    y=plot["depth"],
                    mode="lines",
                    name=name,
                    line={"color": colour, "width": 2, "dash": dash},
                    hovertemplate=f"{name}: %{{x:,.0f}} psi at %{{y:,.2f}} ft<extra></extra>",
                )
            )
    tint = {"abnormal (over)pressure": "#f47230", "subnormal pressure": "#257de0"}
    for label, top_d, base_d in zones:
        if label in tint:
            fig.add_hrect(
                y0=top_d,
                y1=base_d,
                fillcolor=tint[label],
                opacity=0.08,
                line_width=0,
                annotation_text=label,
                annotation_position="top right",
                annotation_font={"size": 10, "color": INK_2},
            )
    fig.update_yaxes(autorange="reversed", title_text=depth_label, tickformat=",.1f")
    fig.update_xaxes(title_text="Pressure (psi)", tickformat=",.0f")
    fig = _base_layout(fig, height=520)
    fig.update_layout(hovermode="closest")
    return fig


def prediction_figure(
    rows: pd.Index,
    actual: pd.Series,
    predicted: pd.Series,
    unit: str,
    fold_starts: list[int],
    model_name: str,
) -> go.Figure:
    """Actual vs out-of-fold prediction in row order, with fold boundaries."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(x=rows, y=actual, mode="lines", name="Actual", line={"color": LINE, "width": 2})
    )
    fig.add_trace(
        go.Scatter(
            x=rows,
            y=predicted,
            mode="lines",
            name=f"{model_name} (held-out prediction)",
            line={"color": CATEGORICAL[0], "width": 2},
        )
    )
    for start in fold_starts[1:]:
        fig.add_vline(x=start, line={"color": "#9a9a9a", "width": 1, "dash": "dot"})
    fig.update_xaxes(title_text="Row (time order) - dotted lines separate test blocks")
    fig.update_yaxes(title_text=f"Value ({unit})" if unit else "Value")
    return _base_layout(fig, height=380)


def importance_figure(importance: pd.Series, labels: dict[str, str]) -> go.Figure:
    imp = importance.sort_values()
    fig = go.Figure(
        go.Bar(
            x=imp.to_numpy(),
            y=[labels.get(i, i) for i in imp.index],
            orientation="h",
            marker={"color": CATEGORICAL[0]},
            hovertemplate="%{y}: %{x:.1%}<extra></extra>",
        )
    )
    fig.update_xaxes(title_text="Share of model importance", tickformat=".0%")
    fig = _base_layout(fig, height=max(240, 34 * len(imp) + 80))
    fig.update_layout(hovermode="closest")
    return fig


def multi_line_figure(
    x_values: list[float],
    series: dict[str, list[float]],
    x_title: str,
    y_title: str,
    log_x: bool = False,
    reverse_y: bool = False,
) -> go.Figure:
    """Several lines of the SAME quantity on one axis (categorical colours in fixed order)."""
    fig = go.Figure()
    for i, (name, ys) in enumerate(series.items()):
        fig.add_trace(
            go.Scatter(
                x=x_values,
                y=ys,
                mode="lines",
                name=name,
                line={"color": CATEGORICAL[i % len(CATEGORICAL)], "width": 2},
                hovertemplate=f"{name}: %{{y:,.1f}}<extra></extra>",
            )
        )
    fig.update_xaxes(title_text=x_title, type="log" if log_x else "linear")
    fig.update_yaxes(title_text=y_title, autorange="reversed" if reverse_y else True)
    fig = _base_layout(fig, height=380)
    if log_x:
        decades = [10.0**e for e in range(-3, 7)]
        fig.update_xaxes(
            tickvals=decades, ticktext=[f"{d:,g}" for d in decades], minor={"showgrid": False}
        )
    return fig


def small_multiples_figure(
    x_values: list[float],
    panels: dict[str, list[float]],
    x_title: str,
    marker_x: float | None = None,
    marker_label: str = "",
) -> go.Figure:
    """One panel per quantity (each with its own axis), sharing x."""
    fig = make_subplots(
        rows=1, cols=len(panels), horizontal_spacing=0.08, subplot_titles=list(panels)
    )
    for i, (name, ys) in enumerate(panels.items(), start=1):
        fig.add_trace(
            go.Scatter(
                x=x_values,
                y=ys,
                mode="lines",
                name=name,
                showlegend=False,
                line={"color": LINE, "width": 2},
                hovertemplate=f"%{{y:,.3f}}<extra>{name}</extra>",
            ),
            row=1,
            col=i,
        )
        fig.update_xaxes(title_text=x_title, row=1, col=i)
        if marker_x is not None:
            fig.add_vline(
                x=marker_x,
                line={"color": CATEGORICAL[1], "width": 1.5, "dash": "dash"},
                row=1,
                col=i,
            )
    if marker_x is not None:
        fig.add_annotation(
            x=marker_x,
            y=0.04,
            xref="x",
            yref="paper",
            text=marker_label,
            showarrow=False,
            xanchor="left",
            xshift=6,
            font={"size": 11, "color": INK},
        )
    fig = _base_layout(fig, height=340)
    fig.update_layout(hovermode="closest")
    return fig


def material_balance_figure(et: list[float], f: list[float], slope: float) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=et,
            y=f,
            mode="markers",
            name="Data (F vs Et)",
            marker={"size": 10, "color": CATEGORICAL[0], "line": {"color": "white", "width": 2}},
            hovertemplate="Et %{x:.5f} rb/STB<br>F %{y:,.0f} rb<extra></extra>",
        )
    )
    xmax = max(et) * 1.1 if et else 1
    fig.add_trace(
        go.Scatter(
            x=[0, xmax],
            y=[0, slope * xmax],
            mode="lines",
            name=f"Fit through origin: N = {slope:,.0f} STB",
            line={"color": LINE, "width": 2, "dash": "dash"},
        )
    )
    fig.update_xaxes(title_text="Et, total expansion (rb/STB)", rangemode="tozero")
    fig.update_yaxes(title_text="F, underground withdrawal (rb)", rangemode="tozero")
    fig = _base_layout(fig, height=400)
    fig.update_layout(hovermode="closest")
    return fig


# Fixed colours per fluid (colour follows the entity, industry convention).
FLUID_COLOURS = {"oil": CATEGORICAL[5], "water": CATEGORICAL[0], "gas": CATEGORICAL[7]}


def production_dashboard(
    data: pd.DataFrame, units: dict[str, str], events: list[tuple[pd.Timestamp, str]] | None = None
) -> go.Figure:
    """Stacked panels sharing the date axis: oil+water rates, gas rate, water cut, GOR."""
    panels = [("rates", f"Oil and water<br>({units.get('oil', '')})")]
    if "gas" in data:
        panels.append(("gas", f"Gas<br>({units.get('gas', '')})"))
    if "water_cut" in data:
        panels.append(("water_cut", "Water cut"))
    if "gor" in data:
        panels.append(("gor", f"GOR<br>({units.get('gor', '')})"))
    fig = make_subplots(rows=len(panels), cols=1, shared_xaxes=True, vertical_spacing=0.03)
    for i, (key, title) in enumerate(panels, start=1):
        if key == "rates":
            for fluid in ("oil", "water"):
                if fluid in data:
                    fig.add_trace(
                        go.Scatter(
                            x=data["date"],
                            y=data[fluid],
                            mode="lines",
                            name=fluid.title(),
                            line={"color": FLUID_COLOURS[fluid], "width": 2},
                            hovertemplate=f"{fluid.title()}: %{{y:,.1f}}<extra></extra>",
                        ),
                        row=i,
                        col=1,
                    )
        else:
            colour = FLUID_COLOURS["gas"] if key == "gas" else LINE
            fig.add_trace(
                go.Scatter(
                    x=data["date"],
                    y=data[key],
                    mode="lines",
                    showlegend=key == "gas",
                    name="Gas" if key == "gas" else title.split("<")[0],
                    line={"color": colour, "width": 2},
                    hovertemplate="%{y:,.3f}<extra></extra>"
                    if key == "water_cut"
                    else "%{y:,.0f}<extra></extra>",
                ),
                row=i,
                col=1,
            )
            if key == "water_cut":
                fig.update_yaxes(tickformat=".0%", row=i, col=1)
        fig.update_yaxes(title_text=title, title_font={"size": 11}, row=i, col=1)
    for date, label in events or []:
        fig.add_vline(x=date, line={"color": "#9a9a9a", "width": 1, "dash": "dot"})
        fig.add_annotation(
            x=date,
            y=1.0,
            yref="paper",
            text=label,
            showarrow=False,
            textangle=-90,
            xanchor="right",
            yanchor="top",
            font={"size": 10, "color": INK_2},
        )
    return _base_layout(fig, height=170 * len(panels) + 80)


def decline_figure(
    dates: pd.Series,
    rates: pd.Series,
    fit_dates: pd.DatetimeIndex,
    fit_rates: list[float],
    history_end: pd.Timestamp,
    holdout_start: pd.Timestamp | None,
    unit: str,
    log_y: bool,
) -> go.Figure:
    fig = go.Figure()
    if holdout_start is not None:
        fig.add_vrect(
            x0=holdout_start,
            x1=history_end,
            fillcolor=CATEGORICAL[3],
            opacity=0.10,
            line_width=0,
            annotation_text="hindcast test period",
            annotation_position="top left",
            annotation_font={"size": 10},
        )
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=rates,
            mode="markers",
            name="History",
            marker={
                "size": 8,
                "color": FLUID_COLOURS["oil"],
                "line": {"color": "white", "width": 1.5},
            },
            hovertemplate="%{x|%Y-%m}: %{y:,.1f}<extra>History</extra>",
        )
    )
    hist = [d <= history_end for d in fit_dates]
    fut = [d >= history_end for d in fit_dates]
    fig.add_trace(
        go.Scatter(
            x=fit_dates[hist],
            y=[r for r, h in zip(fit_rates, hist, strict=True) if h],
            mode="lines",
            name="Arps fit",
            line={"color": LINE, "width": 2},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=fit_dates[fut],
            y=[r for r, f in zip(fit_rates, fut, strict=True) if f],
            mode="lines",
            name="Forecast",
            line={"color": LINE, "width": 2, "dash": "dash"},
        )
    )
    fig.update_yaxes(title_text=f"Rate ({unit})", type="log" if log_y else "linear")
    if log_y:
        fig.update_yaxes(
            dtick=1, tickformat=",.0f", minor={"showgrid": True, "gridcolor": "#f2f2f2"}
        )
    fig.update_xaxes(title_text="Date")
    return _base_layout(fig, height=420)


def ipr_figure(
    rates: list[float], pwf: list[float], test: tuple[float, float], pb: float | None
) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=rates,
            y=pwf,
            mode="lines",
            name="IPR",
            line={"color": FLUID_COLOURS["oil"], "width": 2},
            hovertemplate="q %{x:,.0f} STB/d at pwf %{y:,.0f} psi<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[test[0]],
            y=[test[1]],
            mode="markers",
            name="Test point",
            marker={"size": 11, "color": INK, "line": {"color": "white", "width": 2}},
        )
    )
    if pb is not None:
        fig.add_hline(
            y=pb,
            line={"color": "#9a9a9a", "width": 1, "dash": "dot"},
            annotation_text=f"pb = {pb:,.0f} psi",
            annotation_position="top right",
            annotation_font={"size": 10, "color": INK_2},
        )
    fig.update_xaxes(title_text="Oil rate (STB/d)", rangemode="tozero")
    fig.update_yaxes(title_text="Flowing bottomhole pressure, pwf (psi)", rangemode="tozero")
    fig = _base_layout(fig, height=420)
    fig.update_layout(hovermode="closest")
    return fig
