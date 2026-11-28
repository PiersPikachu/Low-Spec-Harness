@echo off
rem spec_check.bat ^<target vault^> ^<draft vault^> [tokens] - speculative decoding vs the target alone: greedy output must be
rem   identical; speed, tokens per pass. Then the same sampled (temp 0.7). Default 16 tokens: a target streamed from a slow
rem   drive takes (target bytes not pinned / drive speed) per token alone, e.g. 2 min for a 14B on a 150 MB/s USB disk.
rem   example: spec_check.bat D:\models\vault_q4b_huff D:\models\vault_qwen3-0_6b_huff 16
rem   (in PowerShell: .\spec_check.bat ...)
cd /d "%~dp0"
if "%~2"=="" (echo usage: spec_check.bat ^<target vault^> ^<draft vault^> [tokens] & exit /b 2)
set "N=%~3"
if "%N%"=="" set "N=16"
echo [%time%] 1/2 greedy, k=8, %N% tokens: the target alone, then with the draft (no output until it is done)
echo greedy, k=8 > spec_check_log.txt
target\release\cube.exe spec "%~1" "%~2" --tokens %N% --k 8 >> spec_check_log.txt 2>&1
type spec_check_log.txt
echo.
echo [%time%] 2/2 sampled, temp 0.7
echo. >> spec_check_log.txt
echo sampled, temp 0.7 >> spec_check_log.txt
target\release\cube.exe spec "%~1" "%~2" --tokens %N% --k 8 --temp 0.7 --top-p 0.8 --top-k 20 > spec_check_log2.txt 2>&1
type spec_check_log2.txt
type spec_check_log2.txt >> spec_check_log.txt
del spec_check_log2.txt
echo [%time%] done - spec_check_log.txt
