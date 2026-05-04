@echo off
setlocal
cd /d "%~dp0.."
if not exist ".venv\Scripts\python.exe" (
  py -m venv .venv
)
".venv\Scripts\python.exe" -m pip install -e "." >nul
".venv\Scripts\python.exe" -m core.multi_asset_main
