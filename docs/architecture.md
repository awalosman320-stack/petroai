# PETROAI architecture

Four layers; each calls only the layer below.

| Layer | Location | Responsibility |
|---|---|---|
| Presentation | `app/` (Streamlit) | Pages, charts, result cards, chat. No engineering logic. |
| Services | `src/petroai/services/` | Orchestration per module: validate, call core, store, build AI context. |
| Core | `src/petroai/{engineering,data,analytics,ml,ai,documents,reports,units}` | Validated equations, data quality, indicators, ML, Claude client and tools, PDF reading, report export. Pure Python, fully tested. |
| Infrastructure | `src/petroai/{storage,config}`, files | SQLite (SQLAlchemy), immutable raw files, versions, models, logs, settings. |

## Key design rules

1. **Numbers come from code.** Every equation returns a `CalculationResult` (equation, inputs
   with units, steps, assumptions, reference). Claude receives these results or calls the
   calculators as tools (`ai/tools.py`); `ai/guardrails.py` checks numbers in AI text.
2. **Raw data is immutable.** Uploads are stored by SHA-256; cleaning creates new versions.
3. **Units are explicit.** Calculations use published field-unit equations; SI is converted
   at the edges with pint (`units/conversions.py`), always using the 42-gallon oil barrel.
4. **Indicator, prediction and confirmed event are different things** throughout the code
   and UI.
5. **ML is leakage-checked.** Block/well splits by default; random-vs-honest gap, position
   proxies, derived and effect features, and extrapolation are checked before metrics are
   shown.
6. **One registry, many uses.** `engineering/registry.py` drives calculator forms, SI
   conversion, Claude tool schemas and `docs/equations.md`.

## Data flow

Upload -> raw copy + hash -> quality report -> approved cleaned version -> analysis or
calculation -> result object -> dashboard / Claude explanation / report export.
