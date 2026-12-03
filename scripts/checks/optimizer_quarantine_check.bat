@echo off
REM optimizer_quarantine_check.bat - the storage optimizer's reader fix for cube files from other writers
REM (polykv_shared_pool.skill, test_context_d2.skill). Everything it writes stays inside this harness folder;
REM your cubes, Hermes and JEPA are only read.
REM   1. once: copy cube_text_encoder.py (+ the modules it imports) from JEPA\scripts into
REM      tools\storage_optimizer\vendor (the optimizer then needs nothing outside the harness but Python)
REM   2. tools\storage_optimizer\test_variants.py against the reader in tools\storage_optimizer\hermes_patch\staging
REM      (not installed anywhere): recover, exact inverse, Hermes reads them, refusals, S4 gates, S5 bundle gates
REM   3. the planner (read-only on the cubes), plan written to data\optimizer: the two files should no longer be
REM      QUARANTINE
REM Temp files: data\optimizer\tmp. Time: ~1 min. Log: data\logs\optimizer_quarantine_check_log.txt
setlocal EnableDelayedExpansion
cd /d "%~dp0..\.."
set "ROOT=%CD%\"
if not exist data\logs mkdir data\logs
if not defined PY set "PY=C:\Users\1fred\Desktop\AI\JEPA\Cubellm\venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
set "OPT=%ROOT%tools\storage_optimizer"
set "CUBE_OPT_STATE=%ROOT%data\optimizer"
set "CUBE_OPT_HERMES_CCS_DIR=%OPT%\hermes_patch\staging"
set "TMP=%ROOT%data\optimizer\tmp"
set "TEMP=%TMP%"
if not exist "%TMP%" mkdir "%TMP%"
set "LOG=%ROOT%data\logs\optimizer_quarantine_check_log.txt"
> "%LOG%" echo optimizer_quarantine_check %date% %time%  python: %PY%
if not exist "%OPT%\vendor\cube_text_encoder.py" (
  echo [!time!] 1/3 vendoring cube_text_encoder from JEPA\scripts
  >> "%LOG%" echo === vendor_cte
  "%PY%" "%OPT%\vendor_cte.py" "C:\Users\1fred\Desktop\AI\JEPA\scripts" >> "%LOG%" 2>&1
) else (
  echo [!time!] 1/3 cube_text_encoder already vendored
  >> "%LOG%" echo === vendor_cte: already in tools\storage_optimizer\vendor
)
echo [!time!] 2/3 test_variants
>> "%LOG%" echo === test_variants
"%PY%" "%OPT%\test_variants.py" >> "%LOG%" 2>&1
echo [!time!] 3/3 planner (read-only on the cubes)
>> "%LOG%" echo === planner --compat any
"%PY%" "%OPT%\storage_optimizer.py" --compat any >> "%LOG%" 2>&1
if exist "%TMP%" rmdir /s /q "%TMP%"
echo [!time!] done
findstr /c:"vendored" /c:"RESULT" /c:"FAIL" /c:"Traceback" /c:"QUARANTINE" /c:"polykv" /c:"test_context" /c:"status counts" /c:"plan ->" "%LOG%"
echo Log: %LOG%
if not defined CUBE_NOPAUSE pause
