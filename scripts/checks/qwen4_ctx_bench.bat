@echo off
rem qwen4_ctx_bench.bat [VAULT] - the same greedy chat at context 50000, 16384, 4096, then 50000 again (control: the
rem   Windows file cache warms between runs). A smaller context reserves less RAM for the KV cache, so more is left
rem   for the expert cache. Compare tok/s, expert RAM hits and MB read per token. Uses the saved prompt cache (no
rem   12-minute prefix read). About 1-2 minutes per run. Log: data\logs\qwen4_ctx_bench_log.txt
setlocal
cd /d "%~dp0..\.."
set "ROOT=%CD%\"
if not exist data\logs mkdir data\logs
set "LOG=data\logs\qwen4_ctx_bench_log.txt"
set "V=%~1"
if "%V%"=="" set "V=data\vaults\vault_qwen4-35b-a3b-mlx-4bit_huff"
echo qwen4_ctx_bench %date% %time%  vault=%V% > "%LOG%"
for %%C in (50000 16384 4096 50000) do call :run %%C
echo [%time%] done
type "%LOG%"
if not defined CUBE_NOPAUSE pause
exit /b 0

:run
echo [%time%] ctx %1
echo. >> "%LOG%"
echo == ctx %1 == >> "%LOG%"
target\release\cube.exe chat "%V%" --ctx %1 --prompt "Write a short paragraph about how bees make honey." --greedy --no-think --max-new 128 > "%TEMP%\q4ctx_out.txt" 2>&1
set "RC=%errorlevel%"
type "%TEMP%\q4ctx_out.txt" >> "%LOG%"
echo chat exit code %RC% >> "%LOG%"
exit /b 0
