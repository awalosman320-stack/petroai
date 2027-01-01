@echo off
REM Start PETROAI on this computer only (http://localhost:8501).
cd /d "%~dp0"
if exist .venv\Scripts\activate.bat call .venv\Scripts\activate.bat
streamlit run app\Home.py --server.address localhost
