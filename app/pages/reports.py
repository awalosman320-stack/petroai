"""Reports & Documents page: interpret engineering PDFs and build exportable reports."""

from __future__ import annotations

from datetime import date

import pandas as pd
import streamlit as st

from components.charts import production_dashboard, tracks_figure
from components.disclaimers import safety_notice
from components.layout import page_header
from page_registry import get_module
from petroai.ai.client import ClaudeClient
from petroai.ai.context_builder import LABELS
from petroai.ai.errors import AssistantError
from petroai.analytics.production_analysis import ProductionDataError, well_summary
from petroai.config.settings import get_settings
from petroai.documents.pdf_reader import DocumentError
from petroai.engineering.results import CalculationResult
from petroai.reports.builder import (
    CalculationSection,
    ChartSection,
    Report,
    Section,
    TableSection,
    TextSection,
)
from petroai.services.document_service import DocumentService, cited_pages
from petroai.services.drilling_service import DrillingService
from petroai.services.production_service import ProductionService
from petroai.services.report_service import FORMATS, executive_summary, export
from services_cache import dataset_service

page_header(get_module("reports"))
settings = get_settings()
has_key = settings.has_api_key


@st.cache_resource(show_spinner=False)
def _documents(data_dir: str) -> DocumentService:
    return DocumentService(get_settings())


documents = _documents(str(settings.data_dir))
tab_docs, tab_report = st.tabs(["Documents", "Report builder"])

# --- Documents ---------------------------------------------------------------------------------
with tab_docs:
    with st.expander("Upload a PDF", expanded=not documents.stored(), icon=":material/upload:"):
        pdf = st.file_uploader("Engineering report, paper or well document (PDF)", type=["pdf"])
        if pdf is not None and st.button("Add document", type="primary"):
            try:
                with st.spinner("Reading document..."):
                    doc = documents.add(pdf.getvalue(), pdf.name)
            except DocumentError as exc:
                st.error(str(exc))
            else:
                st.session_state["active_doc"] = str(doc.path)
                st.success(
                    f"Stored {doc.name} ({doc.page_count} pages). The file is kept unchanged."
                )
    stored = documents.stored()
    if not stored:
        st.info(
            "No documents yet. Upload a PDF to summarise it, ask questions with page "
            "citations, extract parameters or explain its figures."
        )
    else:
        names = [str(p) for p in stored]
        active = st.session_state.get("active_doc")
        chosen_path = st.selectbox(
            "Document",
            names,
            index=names.index(active) if active in names else 0,
            format_func=lambda p: p.split("/")[-1].split("\\")[-1].split("_", 1)[-1],
        )
        st.session_state["active_doc"] = chosen_path
        try:
            doc = documents.open(next(p for p in stored if str(p) == chosen_path))
        except DocumentError as exc:
            st.error(str(exc))
            st.stop()
        c1, c2, c3 = st.columns(3)
        c1.metric("Pages", doc.page_count)
        c2.metric("Characters of text", f"{doc.char_count:,}")
        c3.metric("Image-only pages", len(doc.scanned_pages))
        if doc.scanned_pages:
            st.warning(
                f"Pages {', '.join(map(str, doc.scanned_pages[:20]))} contain images but "
                "almost no text (likely scanned). Text questions cannot see them; use "
                "'Explain this page' below, which sends the page image.",
                icon=":material/image:",
            )
        if not has_key:
            st.info(
                "Add a Claude API key to .env to summarise documents and ask questions. "
                "The page viewer below works without it."
            )

        sub_sum, sub_ask, sub_params, sub_page = st.tabs(
            ["Summary", "Ask a question", "Extract parameters", "Page viewer"]
        )
        with sub_sum:
            if has_key and st.button("Summarise document", icon=":material/summarize:"):
                try:
                    st.write_stream(documents.summarise(ClaudeClient(settings), doc))
                except AssistantError as exc:
                    st.error(exc.user_message)
        with sub_ask:
            question = st.text_input(
                "Question about this document",
                placeholder="e.g. What mud weight was used in the 8.5 in section, and why?",
            )
            if has_key and question and st.button("Ask", type="primary"):
                try:
                    stream, pages = documents.ask(ClaudeClient(settings), doc, question)
                    answer = st.write_stream(stream)
                except AssistantError as exc:
                    st.error(exc.user_message)
                else:
                    text = answer if isinstance(answer, str) else "".join(map(str, answer))
                    cites = cited_pages(text)
                    outside = [p for p in cites if p not in pages]
                    st.caption(f"Passages sent from pages: {', '.join(map(str, pages))}")
                    if outside:
                        st.warning(
                            f"The answer cites page(s) {outside} that were not in the "
                            "passages provided; check those statements in the PDF."
                        )
                    elif cites:
                        st.success(f"Citations point to provided pages: {cites}")
        with sub_params:
            st.caption(
                "Claude lists numerical parameters with page numbers; PETROAI then checks "
                "that each value is actually written on the cited page."
            )
            if has_key and st.button("Extract parameters", icon=":material/table_view:"):
                try:
                    params = documents.extract_parameters(ClaudeClient(settings), doc)
                except AssistantError as exc:
                    st.error(exc.user_message)
                else:
                    st.session_state[f"params_{doc.sha256}"] = params
            params = st.session_state.get(f"params_{doc.sha256}")
            if params is not None:
                if not params:
                    st.info("No parameters could be extracted.")
                else:
                    frame = pd.DataFrame(
                        [
                            {
                                "Parameter": p.parameter,
                                "Value": p.value,
                                "Unit": p.unit,
                                "Page": p.page,
                                "Verified on page": "yes" if p.verified else "NO",
                                "Context": p.context,
                            }
                            for p in params
                        ]
                    )
                    st.dataframe(frame, width="stretch", hide_index=True)
                    bad = sum(not p.verified for p in params)
                    if bad:
                        st.warning(
                            f"{bad} value(s) were not found on the cited page. Do not use "
                            "them without checking the PDF."
                        )
                    if st.button("Add table to report"):
                        st.session_state.setdefault("report_tables", []).append(
                            (f"Parameters from {doc.name}", frame)
                        )
                        st.toast("Added to report")
        with sub_page:
            number = st.number_input("Page", 1, doc.page_count, 1)
            left, right = st.columns([3, 2])
            left.image(documents.page_image(doc, int(number)), width="stretch")
            with right:
                page = doc.page(int(number))
                with st.expander("Extracted text", expanded=False):
                    st.text(page.text[:5000] or "(no text on this page)")
                with st.spinner("Looking for tables on this page..."):
                    found = documents.tables(doc, int(number))
                for i, table in enumerate(found, start=1):
                    st.caption(f"Table {i}")
                    st.dataframe(table, width="stretch")
                if has_key:
                    ask_fig = st.text_input(
                        "What should Claude explain on this page?",
                        value="Explain the figures and tables on this page.",
                    )
                    if st.button("Explain this page", icon=":material/image_search:"):
                        try:
                            st.markdown(
                                documents.explain_page(
                                    ClaudeClient(settings), doc, int(number), ask_fig
                                )
                            )
                        except AssistantError as exc:
                            st.error(exc.user_message)

# --- Report builder ----------------------------------------------------------------------------
with tab_report:
    c1, c2, c3 = st.columns(3)
    title = c1.text_input("Report title", "Engineering analysis report")
    author = c2.text_input("Author", "")
    project = c3.text_input("Project / well", "")

    sections: list[Section] = []
    st.subheader("Calculations")
    items: list[CalculationResult] = st.session_state.get("report_items", [])
    if not items:
        st.caption(
            "Use **Add to report** on any result card (Reservoir, Production, Calculator) "
            "to collect calculations here."
        )
    keep = []
    for i, res in enumerate(items):
        if st.checkbox(f"{res.summary()}", value=True, key=f"rep_calc_{i}"):
            keep.append(res)
    if items and st.button("Clear calculations", icon=":material/delete:"):
        st.session_state["report_items"] = []
        st.rerun()

    st.subheader("Dataset sections")
    datasets = dataset_service()
    available = datasets.list_datasets()
    chart_failed = False

    def chart_png(fig: object) -> bytes | None:
        global chart_failed
        try:
            return fig.to_image(format="png", width=1000, height=600, scale=2)  # type: ignore[attr-defined,no-any-return]
        except Exception:
            chart_failed = True
            return None

    if available:
        ds = st.selectbox(
            "Dataset",
            [None, *available],
            format_func=lambda d: "None" if d is None else f"#{d.id}  {d.original_filename}",
        )
        if ds is not None:
            include_charts = st.checkbox("Include charts", value=True)
            profile = datasets.profile(ds.id, ds.latest_version)
            if st.checkbox("Data quality summary", value=True):
                issues = pd.DataFrame(
                    [{"Severity": i.severity, "Finding": i.message} for i in profile.report.issues]
                )
                sections.append(
                    TableSection(
                        f"Data quality: {ds.original_filename} (version {ds.latest_version})",
                        issues,
                        f"{profile.report.n_rows:,} rows, {profile.report.n_columns} columns",
                    )
                )
            try:
                pdata = ProductionService(datasets).prepare(ds.id, ds.latest_version)
            except ProductionDataError:
                pdata = None
            if pdata is not None and st.checkbox("Production summary", value=True):
                sections.append(TableSection("Production summary", well_summary(pdata)))
                events = ProductionService.events(pdata)
                if events:
                    sections.append(
                        TableSection(
                            "Detected production events",
                            pd.DataFrame(
                                [
                                    {"Well": e.well, "Date": e.date.date(), "Event": e.message}
                                    for e in events
                                ]
                            ),
                            "Rule-based observations, not diagnoses.",
                        )
                    )
                if include_charts:
                    for well in pdata.wells[:6]:
                        png = chart_png(
                            production_dashboard(
                                pdata.data[pdata.data["well"] == well], pdata.units
                            )
                        )
                        if png:
                            sections.append(ChartSection(f"Production history: {well}", png))
            elif pdata is None and st.checkbox("Drilling indicators", value=True):
                analysis = DrillingService(datasets).analyse(ds.id, ds.latest_version)
                if analysis.events:
                    sections.append(
                        TableSection(
                            "Drilling indicator events",
                            pd.DataFrame(
                                [
                                    {
                                        "Indicator": e.title,
                                        "Start row": e.start_row,
                                        "End row": e.end_row,
                                        "Start depth": e.start_depth,
                                        "Magnitude": e.peak_label,
                                    }
                                    for e in analysis.events
                                ]
                            ),
                            "Indicators are rule-based patterns, not confirmed events.",
                        )
                    )
                if analysis.alerts:
                    sections.append(
                        TextSection(
                            "Alerts",
                            "\n".join(
                                f"- [{a.level}] row {a.start_row}: {a.message}"
                                for a in analysis.alerts
                            ),
                        )
                    )
                tracks = [
                    c
                    for c in ("rop", "flow_excess_pct", "pit_gain", "spp", "overbalance_psi")
                    if c in analysis.data and analysis.data[c].nunique() > 1
                ]
                if include_charts and tracks:
                    png = chart_png(
                        tracks_figure(
                            analysis.data,
                            tracks,
                            LABELS,
                            analysis.units,
                            [(e.kind, e.title, e.start_row, e.end_row) for e in analysis.events],
                        )
                    )
                    if png:
                        sections.append(ChartSection("Drilling parameter tracks", png))
    for name, frame in st.session_state.get("report_tables", []):
        sections.append(TableSection(name, frame))
    if chart_failed:
        st.warning(
            "Charts could not be rendered to images on this computer (kaleido needs "
            "Google Chrome). The report will be built without them."
        )

    st.subheader("Notes")
    notes = st.text_area("Your own notes or conclusions (optional)", height=100)

    calc_sections: list[Section] = [CalculationSection(r) for r in keep]
    body = [*calc_sections, *sections]
    if notes.strip():
        body.append(TextSection("Engineer's notes", notes))
    report = Report(title, author, project, date.today(), body)

    st.subheader("Executive summary")
    if has_key and body and st.button("Draft summary with Claude", icon=":material/edit_note:"):
        try:
            text, unverified = executive_summary(ClaudeClient(settings), report)
            st.session_state["rep_summary"], st.session_state["rep_unverified"] = text, unverified
        except AssistantError as exc:
            st.error(exc.user_message)
    summary = st.text_area(
        "Summary (edit before exporting)", st.session_state.get("rep_summary", ""), height=160
    )
    if st.session_state.get("rep_unverified"):
        st.warning(
            "Numbers in the draft not found in the report content: "
            + ", ".join(f"{v:g}" for v in st.session_state["rep_unverified"])
            + ". Edit or remove them before exporting."
        )
    if summary.strip():
        report.sections.insert(
            0,
            TextSection(
                "Executive summary",
                summary,
                "Drafted with AI assistance from the report content and reviewed by the author.",
            ),
        )

    st.subheader("Export")
    fmt = st.radio("Format", list(FORMATS), horizontal=True)
    if not report.sections:
        st.info("Add at least one calculation, dataset section or note.")
    else:
        ext, mime = FORMATS[fmt]
        data = export(report, fmt)
        filename = f"{title.strip().replace(' ', '_') or 'PETROAI_report'}.{ext}"
        st.download_button(
            f"Download {fmt}",
            data,
            file_name=filename,
            mime=mime,
            type="primary",
            icon=":material/download:",
        )
        st.caption(
            f"{len(report.sections)} sections. The safety statement and references are "
            "always included."
        )

st.divider()
safety_notice(compact=True)
