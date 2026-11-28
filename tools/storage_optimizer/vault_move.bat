@echo off
setlocal
rem Phase 6c: move a disk-bound vault to the faster drive, measured; nothing is ever deleted.
rem   vault_move.bat [vault folder] [python.exe] [nopause]
rem The Optimizer's covered red button (Models tab) runs this elevated through UAC; the elevated process
rem does not inherit the app's environment, so everything comes in as arguments.
cd /d "%~dp0..\.."
if not exist data\logs mkdir data\logs
set "SRC=%~1"
if "%SRC%"=="" set "SRC=D:\models\vaults_parked\vault_hermes14b_huff"
set "PY=%~2"
if "%PY%"=="" set "PY=C:\Users\1fred\Desktop\AI\JEPA\Cubellm\venv\Scripts\python.exe"
if /i "%~3"=="nopause" set "CUBE_NOPAUSE=1"
set "LOG=%CD%\data\logs\vault_move_log.txt"
> "%LOG%" echo vault move %date% %time%
echo [%time%] vault move: %SRC% -^> %CD%\data\vaults   (log: %LOG%)
"%PY%" -u tools\storage_optimizer\vault_move.py --src "%SRC%" --dst-dir "%CD%\data\vaults" --log "%LOG%"
set "RC=%errorlevel%"
echo [%time%] finished, exit %RC%
if not defined CUBE_NOPAUSE pause
exit /b %RC%
