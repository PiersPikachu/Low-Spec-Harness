@echo off
REM gate_levels.bat [lossless vault] - P3: make the size levels of a model and gate them against the lossless model.
REM   1. cube level <lossless> data\levels\<name>_qN --level qN   for q8 q6 q5 q4 (skipped if already there; stops if
REM      C: has less than 20 GB free)
REM   2. cube gate <lossless> <all levels> --tokens 512 --chunk 256 --write
REM      the lossless model runs ONCE over 512 tokens of built-in text; each level then runs the same tokens; per position:
REM      KL(lossless || level), top-token agreement, perplexity. Limits: q8 KL<=0.001 top1>=99%, q6 0.005/98%,
REM      q5 0.01/97%, q4 0.03/95%. Each level vault gets its certificate; a FAILED level is refused by the engine.
REM   3. cube_vault.py info: size, matrix errors and the gate line of every level
REM Default model: D:\models\vaults_parked\vault_hermes14b_huff (Hermes-4-14B, lossless, 19.7 GB on the USB drive).
REM Time on the 14B: about 30-40 min (each level reads the lossless vault once from D: at ~110 MB/s; the gate reads it
REM twice). Disk: the four levels of the 14B take about 31 GB on C: (kept in data\levels for P5).
REM Log: data\logs\gate_levels_log.txt
setlocal EnableDelayedExpansion
cd /d "%~dp0..\.."
set "ROOT=%CD%\"
if not exist data\logs mkdir data\logs
if not exist data\levels mkdir data\levels
set "LOG=%ROOT%data\logs\gate_levels_log.txt"
if not defined PY set "PY=py -3"
set "CUBE=%ROOT%target\release\cube.exe"
set "SRC=%~1"
if "%SRC%"=="" set "SRC=D:\models\vaults_parked\vault_hermes14b_huff"
for %%A in ("%SRC%") do set "NAME=%%~nxA"
> "%LOG%" echo gate_levels %date% %time%  source %SRC%
if not exist "%CUBE%" (echo %CUBE% missing: run build.bat first & >> "%LOG%" echo no cube.exe & goto :done)
set "LEVELS="
for %%L in (q8 q6 q5 q4) do (
  set "OUT=%ROOT%data\levels\!NAME!_%%L"
  if exist "!OUT!\vault.cv8" (
    echo [!time!] %%L: already in data\levels, kept
  ) else (
    for /f %%F in ('powershell -NoProfile -Command "[math]::Floor((Get-PSDrive C).Free/1e9)"') do set FREE=%%F
    if !FREE! LSS 20 (
      echo [!time!] %%L: only !FREE! GB free on C: - stopping here
      >> "%LOG%" echo %%L skipped: !FREE! GB free
      goto :gate
    )
    echo [!time!] %%L: cube level ^(reads the lossless vault, writes data\levels\!NAME!_%%L^)
    >> "%LOG%" echo === level %%L
    "%CUBE%" level "%SRC%" "!OUT!" --level %%L >> "%LOG%" 2>&1
    if !errorlevel! neq 0 (echo     cube level FAILED, see the log & goto :done)
  )
  set "LEVELS=!LEVELS! "!OUT!""
)
:gate
if "!LEVELS!"=="" goto :done
echo [%time%] gate: the lossless model once, then each level (512 tokens)
>> "%LOG%" echo === gate
"%CUBE%" gate "%SRC%" !LEVELS! --tokens 512 --chunk 256 --write >> "%LOG%" 2>&1
echo [%time%] summary
>> "%LOG%" echo === info
for %%L in (q8 q6 q5 q4) do (
  if exist "%ROOT%data\levels\!NAME!_%%L\vault.cv8" %PY% "%ROOT%tools\storage_optimizer\cube_vault.py" info "%ROOT%data\levels\!NAME!_%%L" >> "%LOG%" 2>&1
)
:done
echo.
findstr /c:"level q" /c:"GATE " /c:"certificate" /c:"stored " /c:"gate    " /c:"time " /c:"error" /c:"skipped" "%LOG%"
echo full log: %LOG%
endlocal
if not defined CUBE_NOPAUSE pause
