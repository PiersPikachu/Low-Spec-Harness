@echo off
setlocal
rem Phase 6d: direct (unbuffered) stream reads vs the old buffered path, same vault, same settings as the app
rem (pinned RAM auto, ctx 16384, kv16). The greedy tokens of both runs must be identical.
rem   scripts\checks\io_check.bat [vault]      default: data\vaults\vault_hermes14b_huff
cd /d "%~dp0..\.."
if not exist data\logs mkdir data\logs
set "LOG=data\logs\io_check_log.txt"
set "V=%~1"
if "%V%"=="" set "V=data\vaults\vault_hermes14b_huff"
set "A=data\logs\io_check_buffered.txt"
set "B=data\logs\io_check_auto.txt"
> "%LOG%" echo io check %date% %time%  vault=%V%
echo [%time%] 1/3 cube check --decode %V%
"target\release\cube.exe" check "%V%" --decode >> "%LOG%" 2>&1
echo [%time%] 2/3 bench, buffered reads (the old path)
"target\release\cube.exe" bench "%V%" --prompt 4 --tokens 2 --resident-mb auto --ctx 16384 --kv16 --io-buffered > "%A%" 2>&1
echo [%time%] 3/3 bench, auto (direct when the streamed bytes do not fit the file cache)
"target\release\cube.exe" bench "%V%" --prompt 4 --tokens 2 --resident-mb auto --ctx 16384 --kv16 > "%B%" 2>&1
>> "%LOG%" echo --- buffered
findstr /b "BENCH S D" "%A%" >> "%LOG%"
>> "%LOG%" echo --- auto
findstr /b "BENCH S D" "%B%" >> "%LOG%"
findstr /b "T " "%A%" > "%A%.tok"
findstr /b "T " "%B%" > "%B%.tok"
fc /b "%A%.tok" "%B%.tok" >nul 2>&1 && (>> "%LOG%" echo RESULT: greedy tokens identical) || (>> "%LOG%" echo RESULT: FAIL greedy tokens differ)
del "%A%.tok" "%B%.tok" 2>nul
echo [%time%] done
type "%LOG%"
if not defined CUBE_NOPAUSE pause
