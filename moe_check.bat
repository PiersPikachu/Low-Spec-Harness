@echo off
rem moe_check.bat [^<MoE vault^>] - VRAM expert tier vs the CPU engine (Qwen3-MoE or gpt-oss): RAM cache forced to ~1 MB so
rem   experts run from VRAM; logits, greedy text, tier hits. Default: the tiny Qwen3-MoE test vault in data\test_vaults.
cd /d "%~dp0"
set "V=%~1"
if "%V%"=="" set "V=data\test_vaults\tiny_qmoe_huff"
target\release\cube.exe gpu-check "%V%" --ctx 512 --tokens 16 > moe_check_log.txt 2>&1
echo. >> moe_check_log.txt
echo prefetch 0 vs 2: >> moe_check_log.txt
target\release\cube.exe bench "%V%" --resident-mb 100 --expert-mb 0.006 --tokens 64 >> moe_check_log.txt 2>&1
target\release\cube.exe bench "%V%" --resident-mb 100 --expert-mb 0.006 --tokens 64 --prefetch 2 >> moe_check_log.txt 2>&1
type moe_check_log.txt
