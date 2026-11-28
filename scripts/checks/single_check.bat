@echo off
rem single_check.bat ^<vault folder^> - write the vault as one file (^<vault^>_single\vault.cv8), verify it, run gpu-check on it
rem   example: single_check.bat D:\models\vault_qwen3-0_6b_huff
setlocal
cd /d "%~dp0..\.."
set "ROOT=%CD%\"
if not exist data\logs mkdir data\logs
if "%~1"=="" (echo usage: single_check.bat ^<vault folder^> & exit /b 2)
set "OUT=%~1_single"
if not exist "%OUT%" mkdir "%OUT%"
target\release\cube.exe convert --single "%~1" "%OUT%\vault.cv8" > data\logs\single_check_log.txt 2>&1
if errorlevel 1 (type data\logs\single_check_log.txt & exit /b 1)
target\release\cube.exe check "%OUT%" --decode >> data\logs\single_check_log.txt 2>&1
target\release\cube.exe gpu-check "%OUT%" --ctx 512 --tokens 32 >> data\logs\single_check_log.txt 2>&1
type data\logs\single_check_log.txt
echo.
echo The single-file vault stays in %OUT% (delete it if you do not want it).
