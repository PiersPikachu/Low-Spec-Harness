@echo off
REM app_offload_check.bat - the app path on the lossless 14B with GPU matrix products, draft auto, your Config's tools
REM (3389-token prompt) and thinking, --ctx 8192 (your Config's 40960 reserves ~13.4 GB of RAM for the 14B's KV).
REM One tool round: round 1 reads the whole prompt (the "[round: ...]" line: tokens, seconds), the tool runs, round 2
REM builds the history with the assistant turn - that is where the Hermes template failed before (chat:35).
REM Time: ~12 min. Log: data\logs\app_offload_check_log.txt
setlocal EnableDelayedExpansion
cd /d "%~dp0..\.."
set "ROOT=%CD%\"
if not exist data\logs mkdir data\logs
set "LOG=%ROOT%data\logs\app_offload_check_log.txt"
set "CUBE=%ROOT%target\release\cube.exe"
set "T=%ROOT%data\vaults\vault_hermes14b_huff"
> "%LOG%" echo app_offload_check %date% %time%
if not exist "%CUBE%" (echo %CUBE% missing: run build.bat first & >> "%LOG%" echo no cube.exe & goto :done)
echo [!time!] cube chat, your tools, one tool round, max 160 tokens per round (~12 min)
>> "%LOG%" echo === chat Config tools, 1 tool round
"%CUBE%" chat "%T%" --prompt "In one sentence, what is lossless compression?" --max-new 160 --tool-rounds 1 --draft auto --ctx 8192 >> "%LOG%" 2>&1
echo [!time!] done
findstr /C:"===" /C:"loaded in" /C:"[prompt" /C:"[round" /C:"tokens in" /C:"rror" "%LOG%"
:done
echo Log: %LOG%
if not defined CUBE_NOPAUSE pause
