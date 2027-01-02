"""Known drilling and production columns: names, aliases, units and plausible ranges.

Aliases include the DataDRILL (Zenodo 12759014) abbreviations and common industry
names. Default units are field units. Where a source does not state units, the
unit is recorded as *assumed*, never as fact.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ColumnSpec:
    canonical: str
    label: str
    category: str
    default_unit: str | None
    aliases: tuple[str, ...]
    valid_min: float | None = None  # physically impossible below this (in default unit)
    valid_max: float | None = None  # physically implausible above this
    description: str = ""


SPECS: tuple[ColumnSpec, ...] = (
    # --- Depth ----------------------------------------------------------------
    ColumnSpec(
        "measured_depth",
        "Well depth (MD)",
        "Depth",
        "ft",
        ("welldepth", "md", "measureddepth", "depth", "holedepth", "depthmd", "dept", "dmea"),
        0,
        50_000,
        "Total measured depth of the hole",
    ),
    ColumnSpec(
        "bit_depth",
        "Bit depth",
        "Depth",
        "ft",
        ("bdepth", "bitdepth", "bitpos", "bitposition"),
        0,
        50_000,
    ),
    ColumnSpec(
        "bit_tvd",
        "Bit TVD",
        "Depth",
        "ft",
        ("btbr", "bittvd", "tvd", "trueverticaldepth", "tvde"),
        0,
        50_000,
    ),
    # --- Drilling mechanics ---------------------------------------------------
    ColumnSpec(
        "rop",
        "Rate of penetration",
        "Drilling",
        "ft/hr",
        ("ropen", "rop", "rateofpenetration", "penetrationrate"),
        0,
        1_000,
    ),
    ColumnSpec(
        "wob",
        "Weight on bit",
        "Drilling",
        "lbf",
        ("wobit", "wob", "weightonbit", "bitweight", "swob"),
        0,
        200_000,
    ),
    ColumnSpec(
        "hook_load",
        "Hook load",
        "Drilling",
        "lbf",
        ("hload", "hookload", "hkld", "hkl"),
        0,
        2_000_000,
    ),
    ColumnSpec(
        "rpm",
        "Rotary speed",
        "Drilling",
        "rpm",
        ("rpm", "rotaryspeed", "surfacerpm", "topdrivespeed", "tdrpm"),
        0,
        400,
    ),
    ColumnSpec(
        "torque",
        "Torque",
        "Drilling",
        "ft*lbf",
        ("torque", "tq", "surfacetorque", "tdtorque", "tqa"),
        0,
        100_000,
    ),
    ColumnSpec(
        "string_speed",
        "String moving speed",
        "Drilling",
        None,
        ("smspeed", "stringspeed", "blockvelocity", "blockspeed"),
    ),
    ColumnSpec(
        "bit_size",
        "Bit size",
        "Drilling",
        "in",
        ("bsize", "bitsize", "bitdiameter", "holesize"),
        3,
        36,
    ),
    # --- Hydraulics -----------------------------------------------------------
    ColumnSpec(
        "flow_in",
        "Flow in",
        "Hydraulics",
        None,
        ("fin", "flowin", "flowratein", "mudflowin", "tflo"),
        0,
    ),
    ColumnSpec(
        "flow_out",
        "Flow out",
        "Hydraulics",
        None,
        ("fout", "flowout", "flowrateout", "mudflowout", "returnflowout"),
        0,
    ),
    ColumnSpec(
        "flow_out_pct",
        "Flow out (paddle, % of full scale)",
        "Hydraulics",
        "%",
        ("mfop", "flowoutpct", "flowoutpercent", "flowpaddle", "returnflowpct"),
        0,
        100,
        "Return-line paddle reading; a relative flow-out signal, not a rate",
    ),
    ColumnSpec(
        "flow_rate",
        "Pump flow rate",
        "Hydraulics",
        None,
        ("frate", "flowrate", "pumprate", "gpm", "totalflow"),
    ),
    ColumnSpec(
        "circulation_flow",
        "Circulation flow",
        "Hydraulics",
        None,
        ("circflow", "circulationflow", "circulatingflow"),
    ),
    ColumnSpec(
        "return_flow",
        "Return flow (in - out)",
        "Hydraulics",
        None,
        ("mrflow", "returnflow", "deltaflow", "flowdiff"),
    ),
    ColumnSpec(
        "spp",
        "Standpipe / drill pipe pressure",
        "Hydraulics",
        "psi",
        ("dppress", "spp", "standpipepressure", "drillpipepressure", "sppa"),
        0,
        15_000,
    ),
    ColumnSpec(
        "casing_pressure",
        "Casing pressure",
        "Hydraulics",
        "psi",
        ("cpress", "casingpressure", "chokepressure", "sicp"),
        0,
        15_000,
    ),
    ColumnSpec(
        "pump_speed_1",
        "Mud pump 1 speed",
        "Hydraulics",
        "spm",
        ("mps1", "pump1", "spm1", "mudpump1"),
        0,
        250,
    ),
    ColumnSpec(
        "pump_speed_2",
        "Mud pump 2 speed",
        "Hydraulics",
        "spm",
        ("mps2", "pump2", "spm2", "mudpump2"),
        0,
        250,
    ),
    ColumnSpec(
        "pump_speed_3",
        "Mud pump 3 speed",
        "Hydraulics",
        "spm",
        ("mps3", "pump3", "spm3", "mudpump3"),
        0,
        250,
    ),
    ColumnSpec(
        "strokes_pumped",
        "Strokes pumped",
        "Hydraulics",
        "strokes",
        ("stp", "strokespumped", "totalstrokes", "stks"),
        0,
    ),
    # --- Mud ------------------------------------------------------------------
    ColumnSpec(
        "mud_density",
        "Mud density",
        "Mud",
        "lb/ft3",
        ("fdensity", "muddensity", "mudweight", "mw", "mwin", "fluiddensity", "mwti"),
        0,
    ),
    ColumnSpec(
        "mud_density_out",
        "Mud density out",
        "Mud",
        "lb/ft3",
        ("mdoa", "mudweightout", "mwout", "muddensityout", "densityout"),
        0,
    ),
    ColumnSpec(
        "tank_mud_density",
        "Active tank mud density",
        "Mud",
        "lb/ft3",
        ("amtd", "tankdensity", "activetankdensity"),
        0,
    ),
    ColumnSpec(
        "mud_viscosity",
        "Mud viscosity",
        "Mud",
        "cP",
        ("mvis", "mudviscosity", "viscosity", "funnelvis"),
        0,
    ),
    ColumnSpec(
        "plastic_viscosity",
        "Plastic viscosity",
        "Mud",
        "cP",
        ("atmpv", "pv", "plasticviscosity"),
        0,
        200,
    ),
    ColumnSpec(
        "yield_point", "Yield point", "Mud", "lbf/100ft2", ("atmyp", "yp", "yieldpoint"), 0, 200
    ),
    # --- Well control / pressure ---------------------------------------------
    ColumnSpec(
        "formation_pressure",
        "Formation (pore) pressure",
        "Pressure",
        "psi",
        ("fpress", "formationpressure", "porepressure", "pp", "ppore"),
        0,
        30_000,
    ),
    ColumnSpec(
        "bottomhole_pressure",
        "Wellbore (bottomhole) pressure",
        "Pressure",
        "psi",
        ("wbopress", "bhp", "bottomholepressure", "wellborepressure", "ecdpressure"),
        0,
        30_000,
    ),
    ColumnSpec(
        "pit_gain",
        "Active pit gain/loss",
        "Well control",
        "bbl",
        ("activegl", "pitgain", "gainloss", "pitgainloss", "activegainloss"),
    ),
    ColumnSpec(
        "pit_volume",
        "Active tank volume",
        "Well control",
        "bbl",
        ("atvolume", "pitvolume", "activevolume", "tankvolume", "activepitvolume", "tva"),
        0,
    ),
    # --- Production -----------------------------------------------------------
    ColumnSpec(
        "oil_rate",
        "Oil rate",
        "Production",
        "STB/d",
        ("oilrate", "qo", "oil", "oilprod", "bopd", "boreoilvol", "oilvol", "qoil"),
        0,
    ),
    ColumnSpec(
        "gas_rate",
        "Gas rate",
        "Production",
        "Mscf/d",
        ("gasrate", "qg", "gas", "gasprod", "mscfd", "boregasvol", "gasvol", "qgas"),
        0,
    ),
    ColumnSpec(
        "water_rate",
        "Water rate",
        "Production",
        "STB/d",
        (
            "waterrate",
            "qw",
            "water",
            "waterprod",
            "bwpd",
            "borewatvol",
            "watervol",
            "watvol",
            "qwater",
        ),
        0,
    ),
    ColumnSpec(
        "on_stream_hours",
        "On-stream hours",
        "Production",
        "hr",
        ("onstreamhrs", "onstreamhours", "hoursonline", "uptime", "hoursproduced"),
        0,
        744,
    ),
    ColumnSpec(
        "well",
        "Well name",
        "Identity",
        None,
        (
            "well",
            "wellname",
            "wellid",
            "wellbore",
            "wellborename",
            "npdwellborename",
            "uwi",
            "wellcode",
        ),
    ),
    ColumnSpec(
        "date",
        "Date / time",
        "Time",
        None,
        ("date", "time", "datetime", "timestamp", "proddate", "dateprd"),
    ),
)

BY_CANONICAL: dict[str, ColumnSpec] = {s.canonical: s for s in SPECS}
