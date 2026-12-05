@echo off
rem qwen4_routes.bat [VAULT] [TOKENS] - measurement only: how well each layer's experts could be guessed before its
rem   router runs (the question before any read-ahead is built). Generates TOKENS greedy tokens on two prompts (prose,
rem   code) with --route-probe and prints, per guess, how often all 8 experts were right. Nothing is read ahead.
rem   The "control" guess (a layer's own router input) must be 100%: it checks the scoring.
rem   About 10 minutes per prompt from a USB disk.
setlocal
cd /d "%~dp0..\.."
if not exist data\logs mkdir data\logs
set "LOG=data\logs\qwen4_routes_log.txt"
set "V=%~1"
if "%V%"=="" set "V=D:\models\vault_qwen4-35b-a3b_huff"
set "N=%~2"
if "%N%"=="" set "N=48"
echo [%date% %time%] %V%, %N% tokens per prompt > "%LOG%"
echo [%time%] 1/2 prose prompt
echo == prose == >> "%LOG%"
target\release\cube.exe chat "%V%" --prompt "Explain why the sky is blue to a ten year old." --tools "" --no-think --greedy --max-new %N% --kv-cache-mb 0 --mode auto --route-probe >> "%LOG%" 2>&1
echo [%time%] 2/2 code prompt
echo == code == >> "%LOG%"
target\release\cube.exe chat "%V%" --prompt "Write a Python function that returns the n-th Fibonacci number iteratively." --tools "" --no-think --greedy --max-new %N% --kv-cache-mb 0 --mode auto --route-probe >> "%LOG%" 2>&1
echo [%time%] done >> "%LOG%"
type "%LOG%"
if not defined CUBE_NOPAUSE pause
