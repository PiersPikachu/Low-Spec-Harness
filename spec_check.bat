@echo off
rem spec_check.bat ^<target vault^> ^<draft vault^> - speculative decoding vs the target alone: greedy output must be identical; speed
rem   example: spec_check.bat D:\models\vault_hermes14b_rans D:\models\vault_qwen3-0_6b_huff
cd /d "%~dp0"
if "%~2"=="" (echo usage: spec_check.bat ^<target vault^> ^<draft vault^> & exit /b 2)
echo greedy, k=8 > spec_check_log.txt
target\release\cube.exe spec "%~1" "%~2" --tokens 48 --k 8 >> spec_check_log.txt 2>&1
echo. >> spec_check_log.txt
echo greedy, k=4 >> spec_check_log.txt
target\release\cube.exe spec "%~1" "%~2" --tokens 48 --k 4 >> spec_check_log.txt 2>&1
echo. >> spec_check_log.txt
echo sampled, temp 0.7 >> spec_check_log.txt
target\release\cube.exe spec "%~1" "%~2" --tokens 48 --k 8 --temp 0.7 --top-p 0.8 --top-k 20 >> spec_check_log.txt 2>&1
type spec_check_log.txt
