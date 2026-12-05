@echo off
rem qwen4_hot_bench.bat [VAULT] [TOKENS] - speed with and without the NVMe expert file (qwen4_hot_setup.bat), on a
rem   prompt used by neither setup chat: 1 without, 2 with, 3 without, 4 with (twice each: the drift between runs
rem   shows). All four replies must be the same text. About 6 minutes per run from a USB disk.
setlocal
cd /d "%~dp0..\.."
if not exist data\logs mkdir data\logs
set "LOG=data\logs\qwen4_hot_bench_log.txt"
set "V=%~1"
if "%V%"=="" set "V=D:\models\vault_qwen4-35b-a3b_huff"
set "N=%~2"
if "%N%"=="" set "N=24"
set "C=target\release\cube.exe chat "%V%" --prompt "Name three rivers in Europe and one fact about each." --tools "" --no-think --greedy --max-new %N% --kv-cache-mb 0 --mode auto"
echo [%date% %time%] %V%, %N% tokens > "%LOG%"
echo [%time%] 1/4 without the NVMe file
echo == 1 without == >> "%LOG%"
%C% --no-hot >> "%LOG%" 2>&1
echo [%time%] 2/4 with the NVMe file
echo == 2 with == >> "%LOG%"
%C% >> "%LOG%" 2>&1
echo [%time%] 3/4 without the NVMe file
echo == 3 without == >> "%LOG%"
%C% --no-hot >> "%LOG%" 2>&1
echo [%time%] 4/4 with the NVMe file
echo == 4 with == >> "%LOG%"
%C% >> "%LOG%" 2>&1
echo [%time%] done >> "%LOG%"
type "%LOG%"
if not defined CUBE_NOPAUSE pause
