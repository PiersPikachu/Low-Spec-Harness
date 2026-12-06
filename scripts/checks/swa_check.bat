@echo off
rem swa_check.bat - sliding-window attention against transformers (in .venv: run scripts\adapter\venv_setup.bat and
rem   adapter_gates.bat first): Qwen2 / Qwen3 / Qwen2-MoE / Qwen3-MoE / SmolLM3 with use_sliding_window, with and without
rem   layer_types in config.json, and the sliding-layer KV ring (window + 24 positions) on the windowed gate models.
rem   About a minute.
setlocal
cd /d "%~dp0..\.."
if not exist data\logs mkdir data\logs
set "LOG=data\logs\swa_check_log.txt"
if not exist .venv\Scripts\python.exe (
  echo no .venv: run scripts\adapter\venv_setup.bat first > "%LOG%"
  type "%LOG%"
  goto :end
)
echo [%time%] sliding-window checks (progress in %LOG%)
.venv\Scripts\python.exe tools\adapter\swa_check.py target\release\cube.exe > "%LOG%" 2>&1
type "%LOG%"
:end
if not defined CUBE_NOPAUSE pause
