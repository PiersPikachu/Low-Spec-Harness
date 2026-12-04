@echo off
REM find_py.bat - sets PY (the Python the optimizer scripts run with) when it is not set already:
REM   1. Config optimizer_python in data\harness_config.json (what the app uses)
REM   2. a .venv in the harness folder
REM   3. python, else the py launcher, from PATH
if defined PY goto :eof
set "_HCFG=%~dp0..\..\data\harness_config.json"
if exist "%_HCFG%" for /f "usebackq delims=" %%p in (`powershell -NoProfile -Command "try { (Get-Content -Raw -LiteralPath '%_HCFG%' | ConvertFrom-Json).optimizer_python } catch {}"`) do set "PY=%%p"
if defined PY if not exist "%PY%" set "PY="
if not defined PY if exist "%~dp0..\..\.venv\Scripts\python.exe" set "PY=%~dp0..\..\.venv\Scripts\python.exe"
if not defined PY (where python >nul 2>nul && set "PY=python")
if not defined PY (where py >nul 2>nul && set "PY=py")
if not defined PY echo find_py: no Python found - install Python 3.10+ or set optimizer_python in the Config tab
set "_HCFG="
