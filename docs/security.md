# PETROAI security

## Secrets

- The Claude API key is read only from the environment or the local `.env` file
  (`pydantic-settings`, stored as `SecretStr`). It is never printed, logged or included in
  error messages; log output is filtered for anything shaped like an Anthropic key.
- `.env`, `.streamlit/secrets.toml`, `data/`, `models/`, `logs/` and `*.db` are in
  `.gitignore` and `.dockerignore`. Docker reads `.env` at runtime (`env_file`), so the key is
  never baked into an image.
- `scripts/check_secrets.py` blocks API keys, private keys and tokens. It runs as a
  pre-commit hook (`pre-commit install`) and in CI. A test fails if any secret is found in
  the repository.
- If a key is ever exposed: delete it in the Anthropic Console immediately, create a new one
  and update `.env`. Removing a committed key from Git history is not enough on its own.

## Network exposure

- Streamlit is bound to `localhost` (`.streamlit/config.toml`). Docker publishes the port on
  `127.0.0.1` only. Nobody else on the network can reach the app or spend API credit.
- Before hosting PETROAI on a public server, add authentication, per-user usage limits and
  HTTPS. These are not part of v1.0.

## Uploaded data

- Uploads are limited to CSV, Excel and PDF, 200 MB per file (PDF 100 MB, 500 pages).
- Originals are stored unchanged under their SHA-256 fingerprint and marked read-only;
  cleaning creates new versions. The Data Upload page can verify an original is unchanged.
- PDF text is treated as data: Claude is instructed to ignore instructions embedded in
  documents (prompt-injection guard).
- Data stays on this computer, except the text sent to the Claude API when you use an AI
  feature. Do not upload data you are not allowed to share with a third-party AI provider.

## AI output controls

- Numbers come from validated functions. In "Ask with calculations", every number in
  Claude's answer is checked against the question and the tool results; unmatched numbers
  are flagged. The same check applies to AI report summaries.
- Parameters extracted from PDFs are verified against the text of the cited page.

## Saved models

- Model files (`.joblib`) can execute code when loaded, so PETROAI only loads models from
  its own `models` folder. Never load model files received from someone else.

## Scan results (v1.0.0, 1 January 2027)

| Check | Result |
|---|---|
| Bandit static analysis (src, app, scripts) | No issues (2 low-severity `assert` uses fixed) |
| Secret scan | Clean |
| pip-audit | 1 advisory: Pillow 13.0.0, CVE-2026-137940 |
| Test coverage | 95 % (minimum 90 % enforced) |

**CVE-2026-137940 assessment:** the flaw crashes Pillow when `ImageMath` divide or modulo
runs on a crafted signed 32-bit TIFF. PETROAI never uses `ImageMath` and never opens
user-supplied images with Pillow (uploads are CSV, Excel and PDF; PDFs are rendered by
PyMuPDF). Not reachable. No fixed Pillow release exists yet; CI ignores this single advisory
and the ignore must be removed when a fix is published.
