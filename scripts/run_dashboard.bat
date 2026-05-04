@echo off
setlocal
cd /d "%~dp0.."
if not exist ".venv\Scripts\python.exe" (
  py -m venv .venv
)
".venv\Scripts\python.exe" -m pip install -e ".[dashboard]" >nul
".venv\Scripts\streamlit.exe" run interfaces\streamlit_dashboard\app.py
