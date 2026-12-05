@echo off
rem qwen4_overlap.bat [VAULT] [TOKENS] - Qwen4 speed A/B in one session (VRAM tiers on, same greedy prompt):
rem   1 overlap on, 8 reads at once (new default)   2 overlap off (wait for the reads, then compute: as before)
rem   3 overlap on, 1 read at a time (strict file order)   4 = run 1 again (how much the runs drift: free RAM, OS file cache)
rem   All four replies must be the same text. About 6 minutes per run from a USB disk.
setlocal
cd /d "%~dp0..\.."
if not exist data\logs mkdir data\logs
set "LOG=data\logs\qwen4_overlap_log.txt"
set "V=%~1"
if "%V%"=="" set "V=D:\models\vault_qwen4-35b-a3b_huff"
set "N=%~2"
if "%N%"=="" set "N=24"
set "Q=Name three rivers in Europe and one fact about each."
echo [%date% %time%] %V%, %N% tokens > "%LOG%"
target\release\cube.exe info "%V%" 2>&1 | findstr /b "experts" >> "%LOG%"
echo [%time%] 1/4 overlap on, 8 reads at once
echo == 1 overlap on, 8 reads == >> "%LOG%"
target\release\cube.exe chat "%V%" --prompt "%Q%" --tools "" --no-think --greedy --max-new %N% --kv-cache-mb 0 --mode auto >> "%LOG%" 2>&1
echo [%time%] 2/4 overlap off
echo == 2 overlap off, 8 reads == >> "%LOG%"
target\release\cube.exe chat "%V%" --prompt "%Q%" --tools "" --no-think --greedy --max-new %N% --kv-cache-mb 0 --mode auto --no-overlap >> "%LOG%" 2>&1
echo [%time%] 3/4 overlap on, 1 read at a time
echo == 3 overlap on, 1 read at a time == >> "%LOG%"
target\release\cube.exe chat "%V%" --prompt "%Q%" --tools "" --no-think --greedy --max-new %N% --kv-cache-mb 0 --mode auto --expert-read-threads 1 >> "%LOG%" 2>&1
echo [%time%] 4/4 run 1 again (drift)
echo == 4 overlap on, 8 reads (again) == >> "%LOG%"
target\release\cube.exe chat "%V%" --prompt "%Q%" --tools "" --no-think --greedy --max-new %N% --kv-cache-mb 0 --mode auto >> "%LOG%" 2>&1
echo [%time%] done >> "%LOG%"
type "%LOG%"
if not defined CUBE_NOPAUSE pause
