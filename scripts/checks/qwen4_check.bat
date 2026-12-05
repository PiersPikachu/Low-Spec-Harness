@echo off
rem qwen4_check.bat - the Qwen4-MoE path on the tiny release-layout fixture (tools\qwen4\fixture, made with
rem   transformers 5.26): pack it, compare every packed tensor with the checkpoint, then run the Qwen4 engine against
rem   transformers' golden logits and greedy tokens (prefill, token by token, decode, SETPOS rollback), once with the
rem   default RAM settings, once with weights streamed and a 3-slot expert cache, once with the VRAM tiers (GPU output
rem   layer, experts in VRAM; it must serve some experts from VRAM). Needs Python (no packages).
setlocal
cd /d "%~dp0..\.."
set "ROOT=%CD%\"
if not exist data\logs mkdir data\logs
if not exist data\test_vaults mkdir data\test_vaults
set "LOG=data\logs\qwen4_check_log.txt"
set "V=data\test_vaults\tiny_qwen4"
set "FX=tools\qwen4\fixture"
call "%ROOT%tools\storage_optimizer\find_py.bat"
if not defined PY (
  echo no Python found > "%LOG%"
  type "%LOG%"
  goto :end
)
echo [%time%] pack %FX% -^> %V%
echo == pack == > "%LOG%"
target\release\cube.exe pack "%FX%" "%V%" >> "%LOG%" 2>&1
echo [%time%] verify-source
echo == verify-source == >> "%LOG%"
target\release\cube.exe verify-source "%V%" "%FX%" >> "%LOG%" 2>&1
echo [%time%] parity (default RAM)
echo == parity: default RAM == >> "%LOG%"
"%PY%" tools\adapter\parity.py target\release\cube.exe "%V%" "%FX%\golden.json" >> "%LOG%" 2>&1
echo [%time%] parity (streamed, 3 expert slots)
echo == parity: streamed weights, 3-slot expert cache == >> "%LOG%"
"%PY%" tools\adapter\parity.py target\release\cube.exe "%V%" "%FX%\golden.json" --resident-mb 0 --expert-mb 0.001 >> "%LOG%" 2>&1
echo [%time%] parity (VRAM tiers: output layer + experts on the GPU, 3 RAM slots)
echo == parity: GPU output layer + VRAM expert tier == >> "%LOG%"
"%PY%" tools\adapter\parity.py target\release\cube.exe "%V%" "%FX%\golden.json" --gpu --expert-mb 0.001 >> "%LOG%" 2>&1
echo [%time%] done
type "%LOG%"
:end
if not defined CUBE_NOPAUSE pause
