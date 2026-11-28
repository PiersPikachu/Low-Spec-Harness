@echo off
setlocal
rem Stream reads, three ways on the same vault with the app's settings (pinned RAM auto, ctx 16384, kv16):
rem   1. buffered, one stream ahead   (the engine before 6d)
rem   2. direct, one stream ahead     (6d)
rem   3. auto (direct for big models), two streams ahead   (6e, the default)
rem The greedy tokens of all three must be identical.
rem   scripts\checks\io_check.bat [vault]      default: data\vaults\vault_hermes14b_huff
cd /d "%~dp0..\.."
if not exist data\logs mkdir data\logs
set "LOG=data\logs\io_check_log.txt"
set "V=%~1"
if "%V%"=="" set "V=data\vaults\vault_hermes14b_huff"
set "O=--prompt 4 --tokens 2 --resident-mb auto --ctx 16384 --kv16"
> "%LOG%" echo io check %date% %time%  vault=%V%
echo [%time%] 1/4 cube check --decode %V%
"target\release\cube.exe" check "%V%" --decode >> "%LOG%" 2>&1
echo [%time%] 2/4 bench: buffered, one ahead (before 6d)
"target\release\cube.exe" bench "%V%" %O% --io-buffered --io-ahead 1 > data\logs\io_check_1.txt 2>&1
echo [%time%] 3/4 bench: direct, one ahead (6d)
"target\release\cube.exe" bench "%V%" %O% --io-direct --io-ahead 1 > data\logs\io_check_2.txt 2>&1
echo [%time%] 4/4 bench: auto, two ahead (6e default)
"target\release\cube.exe" bench "%V%" %O% > data\logs\io_check_3.txt 2>&1
for %%i in (1 2 3) do (
  >> "%LOG%" echo --- run %%i
  findstr /b "BENCH S D" data\logs\io_check_%%i.txt >> "%LOG%"
  findstr /b "T " data\logs\io_check_%%i.txt > data\logs\io_check_%%i.tok
)
set "SAME=1"
fc /b data\logs\io_check_1.tok data\logs\io_check_2.tok >nul 2>&1 || set "SAME="
fc /b data\logs\io_check_1.tok data\logs\io_check_3.tok >nul 2>&1 || set "SAME="
if defined SAME (>> "%LOG%" echo RESULT: greedy tokens identical in all 3 runs) else (>> "%LOG%" echo RESULT: FAIL greedy tokens differ)
del data\logs\io_check_*.tok 2>nul
echo [%time%] done
type "%LOG%"
if not defined CUBE_NOPAUSE pause
