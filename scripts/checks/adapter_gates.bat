@echo off
rem adapter_gates.bat [MODEL_TYPE] - the parity gate for every architecture file (or one model type): a tiny random model
rem   of each type built by transformers (in .venv: run scripts\adapter\venv_setup.bat first), packed with the file and
rem   run against transformers' logits and greedy tokens. Results go to data\adapter_gates.json (the Models tab shows them).
rem   About 5-10 seconds per model type.
setlocal
cd /d "%~dp0..\.."
if not exist data\logs mkdir data\logs
set "LOG=data\logs\adapter_gates_log.txt"
if not exist .venv\Scripts\python.exe (
  echo no .venv: run scripts\adapter\venv_setup.bat first > "%LOG%"
  type "%LOG%"
  goto :end
)
echo [%time%] parity gates (progress in %LOG%)
target\release\cube.exe adapt-gate %1 > "%LOG%" 2>&1
findstr /c:"GATE " /c:"adapt-gate:" /c:"error" "%LOG%"
:end
if not defined CUBE_NOPAUSE pause
