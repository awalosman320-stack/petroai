# PETROAI user guide

Start the app with `run_petroai.bat` (Windows) or `./run_petroai.sh` and open http://localhost:8501. Choose
**Field** or **SI** units in the sidebar.

## 1. Data Upload
1. Upload a CSV or Excel file and click **Add dataset**. The original is stored unchanged.
2. **Columns & units** shows what PETROAI recognised. Units marked *assumed default* or
   *unknown* were not stated in the file - confirm them before relying on calculations.
3. **Quality report** lists start-up rows, duplicates, constant or copied columns, level
   shifts and outliers. Outliers are never deleted automatically.
4. **Cleaning** creates a new version from the changes you tick. **Versions** shows history.

## 2. Drilling Intelligence
Pick a (cleaned) drilling dataset. The page lists which analyses the data supports, shows
indicator events (drilling break, flow-out excess, pit gain, SPP drop, underbalance), combined
alerts and parameter tracks. Adjust thresholds under **Detection settings**.
**Explain these findings** asks Claude to interpret PETROAI's computed results.

### Real rig data (e.g. Equinor Volve WITSML logs)
- Volve/WITSML mnemonics are recognised: `DEPTH`/`DMEA`, `ROP`, `SWOB`, `HKLD`, `TQA`, `RPM`,
  `SPPA`, `TFLO` (flow in), `MFOP` (flow-out paddle %), `TVA` (active pit volume), `MWTI`
  (mud weight in), `MDOA` (mud density out), `TVDE`.
- Units in the header (m, kPa, L/min, kkgf, kN.m, m3, g/cm3) are converted to field units in
  the analysis copy, and each conversion is listed in the notes. Barrels are oilfield barrels
  (42 US gal).
- LAS/WITSML null placeholders (-999.25 and similar) and physically impossible values are
  treated as missing in the analysis copy and reported in the quality report. The uploaded
  file is never changed.
- Rows written only by downhole (LWD) tools, with no surface drilling measurements, are skipped
  by the indicators and counted in the notes.
- Without a pit-gain column, the active pit volume is used; without a flow-out rate, the
  flow-out paddle is used, and a paddle rise is ignored when flow in changed by 5 % or more.
- Limitation: depth-indexed logs sampled every metre are a poor basis for kick detection. Pit
  volume on a real rig changes with tank switching and transfers, so expect false alarms.
  Use time-indexed logs (seconds) and the rig's activity codes for kick work.

## 3. Formation Pressure
- **Pressure profile**: pressure vs depth with regimes and equivalent mud weights.
- **ML prediction**: choose target and features, use **depth/time blocks** (recommended),
  then **Train and evaluate**. Read the leakage checks first: if any is red, the scores are
  not credible. Metrics are always on held-out data.
- **Kick label audit**: supervised kick classification is blocked unless labels come from
  the source data, cover at least 5 independent events and are confirmed by you.

## 4. Reservoir Engineering
Five tabs of calculations: rock and volumetrics, flow and productivity, radial diffusivity,
PVT, material balance. Each result shows equation, inputs, steps, assumptions and reference.

## 5. Production Engineering
Load data with date, well and rate columns (or **Load synthetic example**). The dashboard
shows rates, water cut and GOR with detected events. **Decline analysis** fits Arps curves;
check the hindcast error before trusting a forecast. **IPR** builds Vogel or composite curves.

## 6. Engineering Calculator
Search 21 calculators, convert units, or use **Ask with calculations**: Claude chooses the
calculation, PETROAI computes, and every number in the answer is checked. A yellow warning
lists any number that could not be traced - do not rely on those.

## 7. AI Assistant
Mentor chat for concepts and explanations. For numbers, use the calculators.

## 8. Reports & Documents
- **Documents**: upload a PDF, then summarise, ask questions (answers cite pages), extract
  parameters (each is checked against the cited page) or explain a page's figures.
- **Report builder**: click **Add to report** on any result card, add dataset sections and
  notes, optionally draft an AI summary (edit it; flagged numbers must be checked), then
  download Word, PDF or Markdown.

## Good practice
- Work on cleaned dataset versions; keep originals for audit.
- Treat indicators as prompts for investigation, never as confirmed events.
- Never use PETROAI in place of approved well-control procedures or qualified personnel.
