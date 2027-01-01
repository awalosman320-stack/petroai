# PETROAI - Petroleum Engineering AI Assistant

An engineering analysis platform for drilling, formation pressure, reservoir and production
data. **Validated Python functions perform every calculation; Claude explains the results.**

> PETROAI is an advisory and educational tool. Its analyses and AI interpretations are not
> verified operational diagnoses and do not replace approved well-control procedures or
> qualified operational personnel.

## Modules

| Module | What it does |
|---|---|
| Data Upload | CSV/Excel ingestion, column and unit identification, quality report, versioned non-destructive cleaning |
| Drilling Intelligence | Drilling break, flow-out excess, pit gain, SPP drop and underbalance indicators; parameter tracks; AI interpretation |
| Formation Pressure | Pressure profile and regimes; leakage-safe ML prediction (5 models, block splits); kick-label audit |
| Reservoir Engineering | Porosity, permeability, Archie, OOIP, Darcy and radial flow, line-source diffusivity, PVT, Havlena-Odeh material balance |
| Production Engineering | Rate, water cut and GOR dashboards; event detection; Arps decline with hindcast test and EUR; Vogel/composite IPR |
| Engineering Calculator | 21 validated calculators in field or SI units, unit converter, questions answered by Claude through the calculators |
| AI Assistant | Petroleum engineering mentor chat |
| Reports & Documents | PDF Q&A with page citations, verified parameter extraction, figure explanation; Word/PDF/Markdown reports |

Full equation list with units, ranges and references: [docs/equations.md](docs/equations.md).

## Setup (Windows)

Requires Python 3.11 or newer.

```bat
cd C:\Projects\petroai
python -m venv .venv
.venv\Scripts\activate.bat
pip install -e ".[dev]"
copy .env.example .env
notepad .env                      &REM add ANTHROPIC_API_KEY=sk-ant-...
python scripts\check_env.py
run_petroai.bat                   &REM open http://localhost:8501
```

`run_petroai.bat` starts the app for this computer only. Online hosting on Streamlit
Community Cloud is described in [docs/deploy_streamlit_cloud.md](docs/deploy_streamlit_cloud.md).

macOS/Linux: `source .venv/bin/activate`, `cp .env.example .env` and `./run_petroai.sh`.

## Docker (optional)

Needs Docker Desktop. Your `.env` is read at runtime and never copied into the image.

```bat
docker compose up --build
```

Open http://localhost:8501. Data, saved models and logs stay in the local `data`, `models`
and `logs` folders.

## Tests and checks

```bat
pytest -m "not slow"              &REM quick check (seconds)
pytest --cov=petroai              &REM full suite with coverage (minimum 90 %)
ruff check src tests app scripts  &REM lint
mypy                              &REM type check
python scripts\check_secrets.py   &REM secret scan
bandit -q -r src app              &REM security scan
pip-audit --skip-editable         &REM dependency vulnerabilities
```

All of these run automatically on GitHub for every push (`.github/workflows/ci.yml`).
Install the local commit hooks once with `pre-commit install`; they block commits that
contain API keys.

## Documentation

- [User guide](docs/user_guide.md) - how to use each page
- [Equations reference](docs/equations.md) - generated from the code
- [Architecture](docs/architecture.md) - how the parts fit together
- [Security](docs/security.md) - secrets, data handling, scan results

## Project status

- [x] Phase 1 - Architecture
- [x] Phase 2 - Environment
- [x] Phase 3 - Streamlit dashboard
- [x] Phase 4 - Claude API integration
- [x] Phase 5 - Data upload and preprocessing
- [x] Phase 6 - Drilling intelligence
- [x] Phase 7 - Formation pressure intelligence
- [x] Phase 8 - Reservoir engineering
- [x] Phase 9 - Production engineering
- [x] Phase 10 - Engineering calculators
- [x] Phase 11 - Reporting and document interpretation
- [x] Phase 12 - Testing, security and deployment

## Licence

Proprietary - all rights reserved. See [LICENSE](LICENSE).
