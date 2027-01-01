"""Single source of truth for PETROAI pages.

The sidebar, the home dashboard cards and every page header read from this list,
so adding a module means adding one entry here.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class ModuleInfo:
    key: str
    title: str
    icon: str  # Streamlit material icon, e.g. ":material/home:"
    path: str  # relative to the app/ folder
    section: str
    phase: int
    summary: str
    features: tuple[str, ...] = field(default_factory=tuple)


HOME = ModuleInfo(
    key="home",
    title="Dashboard",
    icon=":material/dashboard:",
    path="pages/dashboard.py",
    section="Overview",
    phase=3,
    summary="Overview of PETROAI modules and system status.",
)

MODULES: tuple[ModuleInfo, ...] = (
    ModuleInfo(
        key="data",
        title="Data Upload",
        icon=":material/upload_file:",
        path="pages/data_upload.py",
        section="Data",
        phase=5,
        summary="Upload CSV, Excel and PDF files and get a dataset quality report.",
        features=(
            "Automatic column identification and unit detection",
            "Missing-value, duplicate, outlier and data-type checks",
            "Raw files stored unchanged, with versioned cleaned copies",
        ),
    ),
    ModuleInfo(
        key="drilling",
        title="Drilling Intelligence",
        icon=":material/construction:",
        path="pages/drilling.py",
        section="Engineering modules",
        phase=6,
        summary="Analyse WOB, RPM, ROP, mud weight, flow rate and standpipe pressure.",
        features=(
            "Depth-track plots of drilling parameters",
            "Mechanical specific energy, d-exponent and ECD",
            "Abnormal trend and drilling-problem indicators",
        ),
    ),
    ModuleInfo(
        key="pressure",
        title="Formation Pressure",
        icon=":material/speed:",
        path="pages/formation_pressure.py",
        section="Engineering modules",
        phase=7,
        summary="Pore pressure analysis, ML prediction and kick-indicator monitoring.",
        features=(
            "Pressure and gradient versus measured depth",
            "ML prediction with well-based splits and leakage checks",
            "Kick indicators kept separate from confirmed kick events",
        ),
    ),
    ModuleInfo(
        key="reservoir",
        title="Reservoir Engineering",
        icon=":material/water_drop:",
        path="pages/reservoir.py",
        section="Engineering modules",
        phase=8,
        summary="Porosity, permeability, Darcy and radial flow, PVT and material balance.",
        features=(
            "Equations shown with inputs, units and calculation steps",
            "Radial diffusivity and well productivity",
            "Material balance and reservoir characterisation",
        ),
    ),
    ModuleInfo(
        key="production",
        title="Production Engineering",
        icon=":material/oil_barrel:",
        path="pages/production.py",
        section="Engineering modules",
        phase=9,
        summary="Oil, gas and water rates, water cut, GOR and decline analysis.",
        features=(
            "Production trend dashboards",
            "Arps decline curve fitting",
            "Well performance and inflow analysis",
        ),
    ),
    ModuleInfo(
        key="calculator",
        title="Engineering Calculator",
        icon=":material/calculate:",
        path="pages/calculator.py",
        section="Tools",
        phase=10,
        summary="Validated petroleum engineering equations and unit conversions.",
        features=(
            "SI and field unit conversions",
            "Pressure, flow, fluid and production calculations",
            "Every result traceable to a tested Python function",
        ),
    ),
    ModuleInfo(
        key="assistant",
        title="AI Assistant",
        icon=":material/smart_toy:",
        path="pages/assistant.py",
        section="Tools",
        phase=4,
        summary="Ask petroleum engineering questions and get explained answers.",
        features=(
            "Mentor-style explanations powered by Claude",
            "Separates established principles from assumptions",
            "Explains calculation results from the other modules",
        ),
    ),
    ModuleInfo(
        key="reports",
        title="Reports & Documents",
        icon=":material/description:",
        path="pages/reports.py",
        section="Tools",
        phase=11,
        summary="Interpret engineering PDFs and generate structured reports.",
        features=(
            "PDF text, table and figure extraction",
            "Document question answering",
            "Report export with equations, charts and sources",
        ),
    ),
)

ALL_PAGES: tuple[ModuleInfo, ...] = (HOME, *MODULES)


def get_module(key: str) -> ModuleInfo:
    """Return the page metadata for a key, or raise KeyError."""
    for info in ALL_PAGES:
        if info.key == key:
            return info
    raise KeyError(f"Unknown module key: {key}")
