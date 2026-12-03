@echo off
REM app_offload_check.bat - the app path with GPU matrix products (Config gpu_offload auto), lossless 14B, draft auto.
REM   1. cube chat, no tools: banner must say "matrix products on ..."; stats line: tokens per pass, tree, prompt time
REM   2. cube chat with your Config's tools (3389-token prompt): the prompt read with GPU products, 128 per pass
REM      (before: ~5 tok/s on the CPU, ~11 min for this prompt)
REM Both with --ctx 8192 (your Config's 40960 would reserve ~13.4 GB of RAM for the 14B's KV cache).
REM Time: ~10 min. Log: data\logs\app_offload_check_log.txt
setlocal EnableDelayedExpansion
cd /d "%~dp0..\.."
set "ROOT=%CD%\"
if not exist data\logs mkdir data\logs
set "LOG=%ROOT%data\logs\app_offload_check_log.txt"
set "CUBE=%ROOT%target\release\cube.exe"
set "T=%ROOT%data\vaults\vault_hermes14b_huff"
> "%LOG%" echo app_offload_check %date% %time%
if not exist "%CUBE%" (echo %CUBE% missing: run build.bat first & >> "%LOG%" echo no cube.exe & goto :done)
echo [!time!] 1/2 cube chat, no tools
>> "%LOG%" echo === chat no tools
"%CUBE%" chat "%T%" --prompt "In one sentence, what is lossless compression?" --tools "" --max-new 48 --draft auto --ctx 8192 >> "%LOG%" 2>&1
echo [!time!] 2/2 cube chat, your tools (3389-token prompt, ~6 min)
>> "%LOG%" echo === chat Config tools
"%CUBE%" chat "%T%" --prompt "In one sentence, what is lossless compression?" --max-new 48 --draft auto --ctx 8192 >> "%LOG%" 2>&1
echo [!time!] done
findstr /C:"===" /C:"loaded in" /C:"[prompt" /C:"tokens in" /C:"rror" "%LOG%"
:done
echo Log: %LOG%
if not defined CUBE_NOPAUSE pause
