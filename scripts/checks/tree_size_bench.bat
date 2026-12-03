@echo off
REM tree_size_bench.bat - more draft tokens accepted per pass: bigger and deeper trees on the lossless 14B + 1.7B draft,
REM GPU products, layers held in VRAM (auto). A pass is bound by the SSD (~5.3 s), so extra nodes cost little on the
REM target; the draft pays one step per expanded node. Greedy: every run must print MATCH (same text as the 14B alone).
REM   1. "lossless compression" prompt, depth k=8:  24 / 48 / 64 nodes
REM   2. same prompt, depth k=12:                    24 / 48 / 64 nodes
REM   3. code prompt (the tuner's), k=8 and k=12:     24 / 64 nodes
REM Each run starts with the 14B alone (PLAIN, ~3 min). Close the app and other GPU programs. Time: ~35 min.
REM Log: data\logs\tree_size_bench_log.txt
setlocal EnableDelayedExpansion
cd /d "%~dp0..\.."
set "ROOT=%CD%\"
if not exist data\logs mkdir data\logs
set "LOG=%ROOT%data\logs\tree_size_bench_log.txt"
set "CUBE=%ROOT%target\release\cube.exe"
set "T=%ROOT%data\vaults\vault_hermes14b_huff"
set "D=%ROOT%data\vaults\vault_qwen3-1_7b_huff"
set "CODE=Write a Python function that reverses a string."
> "%LOG%" echo tree_size_bench %date% %time%
if not exist "%CUBE%" (echo %CUBE% missing: run build.bat first & >> "%LOG%" echo no cube.exe & goto :done)
echo [!time!] 1/4 k=8, trees of 24 / 48 / 64 nodes
>> "%LOG%" echo === default prompt, k=8, budgets 24,48,64
"%CUBE%" spec "%T%" "%D%" --tokens 64 --k 8 --tree 3 --tree-budget 24,48,64 --gpu-offload --hold auto >> "%LOG%" 2>&1
echo [!time!] 2/4 k=12, trees of 24 / 48 / 64 nodes
>> "%LOG%" echo === default prompt, k=12, budgets 24,48,64
"%CUBE%" spec "%T%" "%D%" --tokens 64 --k 12 --tree 3 --tree-budget 24,48,64 --gpu-offload --hold auto >> "%LOG%" 2>&1
echo [!time!] 3/4 code prompt, k=8, trees of 24 / 64 nodes
>> "%LOG%" echo === code prompt, k=8, budgets 24,64
"%CUBE%" spec "%T%" "%D%" --tokens 64 --k 8 --tree 3 --tree-budget 24,64 --gpu-offload --hold auto --text "%CODE%" >> "%LOG%" 2>&1
echo [!time!] 4/4 code prompt, k=12, trees of 24 / 64 nodes
>> "%LOG%" echo === code prompt, k=12, budgets 24,64
"%CUBE%" spec "%T%" "%D%" --tokens 64 --k 12 --tree 3 --tree-budget 24,64 --gpu-offload --hold auto --text "%CODE%" >> "%LOG%" 2>&1
echo [!time!] done
findstr /C:"===" /C:"target:" /C:"PLAIN" /C:"TREE" /C:"per target pass" /C:"MATCH" /C:"DIFFER" /C:"rror" "%LOG%"
:done
echo Log: %LOG%
if not defined CUBE_NOPAUSE pause
