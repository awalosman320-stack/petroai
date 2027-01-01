"""Formation Pressure Intelligence page."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from components.charts import importance_figure, prediction_figure, pressure_depth_figure
from components.disclaimers import safety_notice
from components.layout import page_header
from page_registry import get_module
from petroai.ai.context_builder import LABELS
from petroai.analytics.pressure_analysis import pressure_profile
from petroai.config.settings import get_settings
from petroai.ml.label_audit import MIN_INDEPENDENT_EVENTS, candidate_label_columns
from petroai.ml.pipeline import MODEL_FACTORIES
from petroai.ml.splitting import STRATEGY_HELP
from petroai.services.pressure_service import PressureService
from services_cache import dataset_service

SEVERITY = {"critical": st.error, "warning": st.warning, "ok": st.success, "info": st.info}

page_header(get_module("pressure"))
datasets = dataset_service()
service = PressureService(datasets)

available = datasets.list_datasets()
if not available:
    st.info("Upload a dataset on the **Data Upload** page first.", icon=":material/upload_file:")
    st.stop()

ids = [d.id for d in available]
active = st.session_state.get("active_dataset_id")
col_a, col_b = st.columns([3, 1])
chosen = col_a.selectbox(
    "Dataset",
    available,
    index=ids.index(active) if active in ids else 0,
    format_func=lambda d: f"#{d.id}  {d.original_filename}",
)
st.session_state["active_dataset_id"] = chosen.id
versions = sorted(v.version for v in chosen.versions)
version = col_b.selectbox(
    "Version",
    versions,
    index=len(versions) - 1,
    format_func=lambda v: "v0 (original)" if v == 0 else f"v{v} (cleaned)",
)
ws = service.workspace(chosen.id, version)
if ws.analysis.excluded_rows:
    st.caption(
        f":material/info: {len(ws.analysis.excluded_rows)} start-up/duplicate rows are "
        "excluded from this page's analysis."
    )

with st.expander(
    "Prediction, anomaly and confirmed kick are different things", icon=":material/rule:"
):
    st.markdown(
        "- **Prediction**: a model's estimate of a value (e.g. formation pressure) from other "
        "measurements. Only as good as its held-out score.\n"
        "- **Anomaly / indicator**: data departing from its normal pattern (e.g. flow-out "
        "above flow-in). Consistent with an event, but has other possible causes.\n"
        "- **Confirmed kick**: an influx verified on the rig (flow check, shut-in pressures). "
        "Only verified labels from the source data can represent this."
    )

tab_profile, tab_ml, tab_labels = st.tabs(["Pressure profile", "ML prediction", "Kick label audit"])

# --- Pressure profile ---------------------------------------------------------------
with tab_profile:
    profile = ws.profile
    if profile is None:
        st.info(
            "This dataset has no formation pressure column with depth, so no pressure "
            "profile can be drawn."
        )
    else:
        normal = st.number_input(
            "Normal pore pressure gradient (psi/ft)",
            0.40,
            0.55,
            profile.normal_gradient,
            0.005,
            format="%.3f",
            help="0.433 fresh water, 0.465 typical saline formation water.",
        )
        profile = pressure_profile(service.ml_data(ws), normal) or profile
        zones = [(z.classification, z.top_depth, z.base_depth) for z in profile.zones]
        st.plotly_chart(
            pressure_depth_figure(profile.data, zones, f"Depth ({profile.depth_column}, ft)"),
            width="stretch",
        )
        for note in profile.notes:
            st.caption(note)
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Regime": z.classification,
                        "Top (ft)": round(z.top_depth, 2),
                        "Base (ft)": round(z.base_depth, 2),
                        "Rows": z.n_rows,
                        "Mean gradient (psi/ft)": round(z.mean_gradient_psi_ft, 4),
                        "Mean EMW (ppg)": round(z.mean_emw_ppg, 2),
                    }
                    for z in profile.zones
                ]
            ),
            width="stretch",
            hide_index=True,
        )
        st.caption(
            f"Regime = formation pressure gradient vs the normal gradient of "
            f"{profile.normal_gradient:.3f} psi/ft (± {profile.margin_psi_ft} psi/ft). "
            "EMW = equivalent mud weight needed to balance the formation."
        )

# --- ML prediction ----------------------------------------------------------------------
with tab_ml:
    targets = service.candidate_targets(ws)
    if not targets:
        st.info("No numeric target available.")
    else:
        target = st.selectbox("Target to predict", targets, format_func=lambda c: LABELS.get(c, c))
        all_cols = [c for c in service.ml_data(ws).columns if c != target]
        features = st.multiselect(
            "Features",
            all_cols,
            default=service.default_features(ws, target),
            format_func=lambda c: LABELS.get(c, c),
            help="Defaults exclude depth columns and PETROAI-calculated "
            "columns, which leak information about the target.",
        )
        c1, c2 = st.columns(2)
        strategy = c1.radio(
            "Split strategy",
            ["block", "random"],
            format_func=lambda s: {
                "block": "Depth/time blocks (recommended)",
                "random": "Random (comparison only)",
            }[s],
        )
        c1.caption(STRATEGY_HELP[strategy])
        n_splits = c2.slider("Number of folds", 3, 10, 5)
        models = c2.multiselect("Models", list(MODEL_FACTORIES), default=list(MODEL_FACTORIES))

        key = f"ml_{chosen.id}_{version}"
        if st.button("Train and evaluate", type="primary", disabled=not (features and models)):
            with st.spinner("Cross-validating and running leakage checks..."):
                try:
                    st.session_state[key] = service.train(
                        ws, target, features, models, strategy, n_splits
                    )  # type: ignore[arg-type]
                except ValueError as exc:
                    st.error(str(exc))

        if key in st.session_state:
            run, report = st.session_state[key]
            st.subheader("Leakage and generalisation checks")
            for f in report.findings:
                SEVERITY[f.severity](f"**{f.check}**: {f.message}")
            if not report.credible:
                st.error(
                    "Critical leakage found: the scores below are not credible until it is fixed.",
                    icon=":material/gpp_bad:",
                )
            if run.strategy == "random":
                st.warning("These scores use a random split and are shown for comparison only.")

            st.subheader("Held-out performance")
            st.dataframe(
                run.table().round({"MAE": 2, "RMSE": 2, "R²": 3}), width="stretch", hide_index=True
            )
            unit = ws.analysis.units.get(target, "")
            st.caption(
                f"All metrics are computed on rows each model did not train on. "
                f"MAE and RMSE are in {unit or 'target units'}."
            )

            names = [r.name for r in run.results]
            pick = st.selectbox("Inspect model", names)
            result = next(r for r in run.results if r.name == pick)
            data = service.ml_data(ws).loc[run.row_index]
            starts = (
                [int(run.row_index[f.test.min()]) for f in run.folds]
                if run.strategy == "block"
                else []
            )
            st.plotly_chart(
                prediction_figure(
                    data.index,
                    pd.Series(run.y, data.index),
                    pd.Series(result.predictions, data.index),
                    unit,
                    starts,
                    pick,
                ),
                width="stretch",
            )
            st.plotly_chart(importance_figure(result.importance, LABELS), width="stretch")
            st.caption("Importance shows what the model relied on, not what causes the target.")

            if st.button("Save this model", icon=":material/save:"):
                path = service.save(
                    run,
                    result,
                    report,
                    get_settings().models_dir,
                    {
                        "id": chosen.id,
                        "file": chosen.original_filename,
                        "version": version,
                        "sha256": chosen.sha256,
                    },
                )
                st.success(
                    f"Saved to models/{path.name} with its metadata (.json)."
                    + ("" if report.credible else " Marked as FAILED leakage checks.")
                )

# --- Label audit ------------------------------------------------------------------------
with tab_labels:
    st.markdown(
        "Supervised kick classification needs **verified** labels. This audit checks "
        "them before any training is allowed."
    )
    candidates = candidate_label_columns(ws.frame)
    options = [None, *candidates, "__derived__"]
    choice = st.selectbox(
        "Label source",
        options,
        format_func=lambda c: {
            None: "No label column",
            "__derived__": "Derive from PETROAI indicators (review only)",
        }.get(c, str(c)),
    )
    if not candidates:
        st.caption("No column in this dataset looks like a kick label.")
    audit = service.audit_labels(ws, choice)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Label source", audit.source)
    m2.metric("Positive rows", f"{audit.positives:,} ({audit.positive_share:.1%})")
    m3.metric("Independent events", audit.independent_events)
    m4.metric(
        "Agreement with flow/pit indicators",
        "-" if audit.agreement_positive is None else f"{audit.agreement_positive:.0%}",
    )
    for issue in audit.issues:
        st.warning(issue, icon=":material/report:")
    if audit.event_ranges:
        rows = ws.analysis.data.index
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Event": i + 1,
                        "Start row": int(rows[a]),
                        "End row": int(rows[b]),
                        "Rows": b - a + 1,
                    }
                    for i, (a, b) in enumerate(audit.event_ranges)
                ]
            ),
            width="stretch",
            hide_index=True,
        )

    if audit.eligible:
        confirmed = st.checkbox(
            "I confirm these labels come from verified rig events "
            "(flow checks / shut-in records), not from rules or guesses."
        )
        if confirmed:
            feats = st.multiselect(
                "Classifier features",
                service.default_features(ws, "__none__"),
                default=service.default_features(ws, "__none__"),
                format_func=lambda c: LABELS.get(c, c),
            )
            if feats and st.button("Train kick classifier (block-based CV)", type="primary"):
                result = service.classify(ws, choice, feats)
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Precision", f"{result.precision:.2f}")
                c2.metric("Recall", f"{result.recall:.2f}")
                c3.metric("F1", f"{result.f1:.2f}")
                c4.metric("Events detected", f"{result.events_detected}/{result.events_total}")
                st.caption(
                    "Held-out blocks only. Event recall counts an event as detected if "
                    "any of its rows is flagged. This is still decision support, not "
                    "a replacement for rig procedures."
                )
    else:
        st.error(
            f"Supervised kick classification is **blocked** for this dataset. It needs "
            f"labels from the source data, at least {MIN_INDEPENDENT_EVENTS} independent "
            "events, reasonable class balance and your confirmation. Use the indicator-based "
            "detection on the Drilling Intelligence page instead.",
            icon=":material/block:",
        )

st.divider()
safety_notice(compact=True)
