@echo off
REM kv_cache_check.bat - saved prompt cache (system + tool descriptions) on the lossless 14B.
REM   1. cube kvcheck Qwen3-0.6B --gpu-offload: save 30 tokens, load into a new engine, 10 more tokens - logits
REM      bit-identical to one 40-token pass; a cache with other tokens is refused
REM   2. cube chat 14B, your tools, greedy, no tool round, twice: run 1 reads the 3389-token prompt and saves the shared
REM      prefix to data\kv_cache (~1.1 GB); run 2 (a new process, like reopening the app) loads it. The "[round: ...]"
REM      lines show the time; the two answers must be IDENTICAL.
REM Time: ~10 min. Log: data\logs\kv_cache_check_log.txt
setlocal EnableDelayedExpansion
cd /d "%~dp0..\.."
set "ROOT=%CD%\"
if not exist data\logs mkdir data\logs
set "LOG=%ROOT%data\logs\kv_cache_check_log.txt"
set "CUBE=%ROOT%target\release\cube.exe"
set "S=%ROOT%data\vaults\vault_qwen3-0_6b_huff"
set "T=%ROOT%data\vaults\vault_hermes14b_huff"
set "A1=%ROOT%data\logs\kv_cache_answer1.txt"
set "A2=%ROOT%data\logs\kv_cache_answer2.txt"
> "%LOG%" echo kv_cache_check %date% %time%
if not exist "%CUBE%" (echo %CUBE% missing: run build.bat first & >> "%LOG%" echo no cube.exe & goto :done)
echo [!time!] 1/3 kvcheck Qwen3-0.6B on the GPU path
>> "%LOG%" echo === kvcheck 0.6B --gpu-offload
"%CUBE%" kvcheck "%S%" --gpu-offload >> "%LOG%" 2>&1
set "Q=In one sentence, what is lossless compression?"
echo [!time!] 2/3 cube chat 14B, run 1 (reads the prompt, saves the cache, ~7 min)
>> "%LOG%" echo === chat run 1
"%CUBE%" chat "%T%" --prompt "%Q%" --greedy --max-new 64 --tool-rounds 0 --draft auto --ctx 8192 > "%A1%" 2>> "%LOG%"
type "%A1%" >> "%LOG%"
echo [!time!] 3/3 cube chat 14B, run 2 (loads the cache)
>> "%LOG%" echo === chat run 2
"%CUBE%" chat "%T%" --prompt "%Q%" --greedy --max-new 64 --tool-rounds 0 --draft auto --ctx 8192 > "%A2%" 2>> "%LOG%"
type "%A2%" >> "%LOG%"
findstr /v /c:"tokens in" "%A1%" > "%A1%.txt"
findstr /v /c:"tokens in" "%A2%" > "%A2%.txt"
fc /b "%A1%.txt" "%A2%.txt" >nul && (>> "%LOG%" echo ANSWERS IDENTICAL) || (>> "%LOG%" echo ANSWERS DIFFER)
echo [!time!] done
findstr /C:"===" /C:"bit-identical" /C:"other tokens" /C:"CHECK" /C:"[round" /C:"tokens in" /C:"ANSWERS" /C:"rror" "%LOG%"
:done
echo Log: %LOG%
if not defined CUBE_NOPAUSE pause
