@echo off
REM Text-cube migration (Phase 3). Default target S1 = ccs_v1_min (Hermes readers unchanged).
REM   migrate.bat            dry run: every gate, nothing written
REM   migrate.bat apply      migrate READY files: backup -> atomic replace -> manifest line
REM   migrate.bat revert     restore every migrated file to its original bytes (sha256-checked)
REM Gates per file: canonical hash, real Hermes CubeContextStore decompress_all, exact inverse.
REM Backups: storage_optimizer\backup\   Manifest: storage_optimizer\translate_manifest.jsonl
REM Log: storage_optimizer\migrate_log.txt
setlocal
cd /d "%~dp0"
if not defined PY set "PY=C:\Users\1fred\Desktop\AI\JEPA\Cubellm\venv\Scripts\python.exe"
set "LOG=%~dp0migrate_log.txt"
set "MODE=%~1"
if "%MODE%"=="" set "MODE=dry"
echo [%time%] migrate mode=%MODE%
if /i "%MODE%"=="dry"    "%PY%" cube_translate.py --to ccs_v1_min > "%LOG%" 2>&1
if /i "%MODE%"=="apply"  "%PY%" cube_translate.py --to ccs_v1_min --apply > "%LOG%" 2>&1
if /i "%MODE%"=="revert" "%PY%" cube_translate.py --to ccs_v1 --apply > "%LOG%" 2>&1
echo [%time%] finished, exit code %errorlevel%
findstr /b /c:"mode=" /c:"status:" /c:"bytes" /c:"GATE_FAIL" /c:"REFUSED" /c:"Traceback" /c:"dry run" /c:"backups" /c:"manifest" "%LOG%"
echo full log: %LOG%
endlocal
if not defined CUBE_NOPAUSE pause
