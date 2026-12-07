@echo off
rem qwen4_verify_cost.bat [VAULT] - before building speculative decoding (e.g. the DFlash2 drafter) for Qwen4: what
rem   checking a block of 8 drafted tokens costs against generating one token, with the VRAM tiers and the NVMe expert
rem   file as chat uses them. A block needs the experts of all 8 tokens, so on a model read from disk it can cost several
rem   single tokens; the speedup a drafter can give is (tokens kept per check) x (one token) / (one block).
rem   Needs .venv (scripts\adapter\venv_setup.bat). About 8 minutes.
setlocal
cd /d "%~dp0..\.."
if not exist data\logs mkdir data\logs
set "LOG=data\logs\qwen4_verify_cost_log.txt"
set "V=%~1"
if "%V%"=="" set "V=D:\models\vault_qwen4-35b-a3b_huff"
if not exist .venv\Scripts\python.exe (
  echo no .venv: run scripts\adapter\venv_setup.bat first > "%LOG%"
  type "%LOG%"
  goto :end
)
set "HOT="
if exist "data\hot_experts\%~n1\hot.json" set "HOT=--hot data\hot_experts\%~n1"
if "%~1"=="" if exist "data\hot_experts\vault_qwen4-35b-a3b_huff\hot.json" set "HOT=--hot data\hot_experts\vault_qwen4-35b-a3b_huff"
echo [%date% %time%] %V% %HOT% > "%LOG%"
echo [%time%] measuring (progress in %LOG%)
.venv\Scripts\python.exe tools\spec\verify_cost.py target\release\cube.exe "%V%" --gpu %HOT% >> "%LOG%" 2>&1
echo [%time%] done >> "%LOG%"
type "%LOG%"
:end
if not defined CUBE_NOPAUSE pause
