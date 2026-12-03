@echo off
REM prefill_check.bat - where the time goes before the first token on the lossless 14B (streamed from C:).
REM   1. prompt size: cube chat --count with your Config's tools, then with no tools (instant, nothing generated)
REM   2. prompt reading speed: cube bench, 256-token prompt, 32 / 64 / 128 tokens per weight pass (--batch)
REM   3. the app path with no tools: cube chat --draft auto --ctx 4096 - the stats line now shows the prompt's
REM      tokens and how long reading it took (dense models that stream now read 64 prompt tokens per pass)
REM Time: ~8 min. Log: data\logs\prefill_check_log.txt
setlocal EnableDelayedExpansion
cd /d "%~dp0..\.."
set "ROOT=%CD%\"
if not exist data\logs mkdir data\logs
set "LOG=%ROOT%data\logs\prefill_check_log.txt"
set "CUBE=%ROOT%target\release\cube.exe"
set "T=%ROOT%data\vaults\vault_hermes14b_huff"
> "%LOG%" echo prefill_check %date% %time%
if not exist "%CUBE%" (echo %CUBE% missing: run build.bat first & >> "%LOG%" echo no cube.exe & goto :done)
if not exist "%T%\vault.bin" (echo %T% missing & >> "%LOG%" echo no 14B vault & goto :done)
echo [!time!] 1/3 prompt size with your tools, then without
>> "%LOG%" echo === prompt size, Config tools
"%CUBE%" chat "%T%" --prompt "In one sentence, what is lossless compression?" --count >> "%LOG%" 2>&1
>> "%LOG%" echo === prompt size, no tools
"%CUBE%" chat "%T%" --prompt "In one sentence, what is lossless compression?" --tools "" --count >> "%LOG%" 2>&1
for %%B in (32 64 128) do (
  echo [!time!] 2/3 prompt reading, 256 tokens, %%B per pass
  >> "%LOG%" echo === bench prompt 256, batch %%B
  "%CUBE%" bench "%T%" --prompt 256 --tokens 1 --batch %%B >> "%LOG%" 2>&1
)
echo [!time!] 3/3 cube chat, no tools, draft auto, ctx 4096
>> "%LOG%" echo === cube chat no tools
"%CUBE%" chat "%T%" --prompt "In one sentence, what is lossless compression?" --tools "" --max-new 48 --draft auto --ctx 4096 >> "%LOG%" 2>&1
echo [!time!] done
findstr /C:"===" /C:"PROMPT" /C:"prefill_ms" /C:"prompt " /C:"speculative" /C:"rror" "%LOG%"
:done
echo Log: %LOG%
if not defined CUBE_NOPAUSE pause
