@echo off
rem qwen4_bench.bat [VAULT] [TOKENS] - Qwen4 speed: CPU only (RAM expert cache) vs with the VRAM tiers (output layer
rem   + experts evicted from RAM kept in VRAM). Same greedy prompt both times; the replies must be the same text.
rem   Each run prints tok/s and where the experts came from (RAM / VRAM / disk). About 10-15 minutes per run from a USB disk.
setlocal
cd /d "%~dp0..\.."
if not exist data\logs mkdir data\logs
set "LOG=data\logs\qwen4_bench_log.txt"
set "V=%~1"
if "%V%"=="" set "V=D:\models\vault_qwen4-35b-a3b_huff"
set "N=%~2"
if "%N%"=="" set "N=24"
set "Q=Name three rivers in Europe and one fact about each."
echo [%date% %time%] %V%, %N% tokens > "%LOG%"
echo [%time%] 1/2 CPU only (mode cpu)
echo == mode cpu == >> "%LOG%"
target\release\cube.exe chat "%V%" --prompt "%Q%" --tools "" --no-think --greedy --max-new %N% --kv-cache-mb 0 --mode cpu >> "%LOG%" 2>&1
echo [%time%] 2/2 with VRAM tiers (mode auto)
echo == mode auto (VRAM tiers) == >> "%LOG%"
target\release\cube.exe chat "%V%" --prompt "%Q%" --tools "" --no-think --greedy --max-new %N% --kv-cache-mb 0 --mode auto >> "%LOG%" 2>&1
echo [%time%] done >> "%LOG%"
type "%LOG%"
if not defined CUBE_NOPAUSE pause
