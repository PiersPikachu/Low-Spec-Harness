@echo off
rem moe_check.bat [^<MoE vault^>] - VRAM expert tier vs the CPU engine (Qwen3-MoE or gpt-oss): RAM cache forced to top_k slots
rem   so experts run from VRAM (the check fails if none did); logits, greedy text, tier hits. Then prefetch off vs on.
rem   Default: the tiny Qwen3-MoE test vault in data\test_vaults.
setlocal
cd /d "%~dp0..\.."
set "ROOT=%CD%\"
if not exist data\logs mkdir data\logs
set "V=%~1"
if "%V%"=="" set "V=data\test_vaults\tiny_qmoe_huff"
echo [%time%] gpu-check %V%
target\release\cube.exe gpu-check "%V%" --ctx 512 --tokens 16 > data\logs\moe_check_log.txt 2>&1
echo. >> data\logs\moe_check_log.txt
echo prefetch 0 vs 2: >> data\logs\moe_check_log.txt
target\release\cube.exe bench "%V%" --resident-mb 100 --expert-mb 0.006 --tokens 64 2>&1 | findstr /v /b "T " >> data\logs\moe_check_log.txt
target\release\cube.exe bench "%V%" --resident-mb 100 --expert-mb 0.006 --tokens 64 --prefetch 2 2>&1 | findstr /v /b "T " >> data\logs\moe_check_log.txt
type data\logs\moe_check_log.txt
