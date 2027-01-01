#!/usr/bin/env sh
# Start PETROAI on this computer only (http://localhost:8501).
cd "$(dirname "$0")" || exit 1
[ -f .venv/bin/activate ] && . .venv/bin/activate
exec streamlit run app/Home.py --server.address localhost
