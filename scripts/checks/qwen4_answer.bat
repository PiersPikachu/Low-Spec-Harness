@echo off
rem qwen4_answer.bat [VAULT] - a quick sanity reply from a packed Qwen4 vault: greedy, no tools, thinking off.
rem   A wrong engine shows here as word salad; a right one answers "Paris". About 10 minutes from a USB disk
rem   (the prompt's pass reads most experts once, then each new token about 1.3 GB of experts).
setlocal
cd /d "%~dp0..\.."
if not exist data\logs mkdir data\logs
set "LOG=data\logs\qwen4_answer_log.txt"
set "V=%~1"
if "%V%"=="" set "V=D:\models\vault_qwen4-35b-a3b_huff"
echo [%time%] asking %V% (output in %LOG%)
echo [%date% %time%] %V% > "%LOG%"
target\release\cube.exe chat "%V%" --prompt "What is the capital of France? Answer in one word." --tools "" --no-think --greedy --max-new 6 >> "%LOG%" 2>&1
echo [%time%] done >> "%LOG%"
type "%LOG%"
if not defined CUBE_NOPAUSE pause
