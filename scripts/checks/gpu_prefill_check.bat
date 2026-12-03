@echo off
REM gpu_prefill_check.bat - prompts with the tile32r64 kernel (gpubench: 65.9 ms vs 135.4 ms mvb_dense32 on the 14B's
REM 5120 x 17408 matrix, 512 tokens, bit-identical).
REM   1. cube kvcheck Qwen3-0.6B --gpu-offload: 40-token pass (tiled kernel) vs 30 + 10 (fused kernel) - bit-identical
REM   2. cube bench 14B --gpu-offload, 512-token prompt, 512 per pass (before: 27.4 s, products 22.1 s)
REM   3. cube chat 14B, your tools, prompt cache off: the whole 3389-token prompt (before: 329.2 s)
REM Time: ~5 min. Log: data\logs\gpu_prefill_check_log.txt
setlocal EnableDelayedExpansion
cd /d "%~dp0..\.."
set "ROOT=%CD%\"
if not exist data\logs mkdir data\logs
set "LOG=%ROOT%data\logs\gpu_prefill_check_log.txt"
set "CUBE=%ROOT%target\release\cube.exe"
set "S=%ROOT%data\vaults\vault_qwen3-0_6b_huff"
set "T=%ROOT%data\vaults\vault_hermes14b_huff"
> "%LOG%" echo gpu_prefill_check %date% %time%
if not exist "%CUBE%" (echo %CUBE% missing: run build.bat first & >> "%LOG%" echo no cube.exe & goto :done)
echo [!time!] 1/3 kvcheck Qwen3-0.6B on the GPU path
>> "%LOG%" echo === kvcheck 0.6B --gpu-offload
"%CUBE%" kvcheck "%S%" --gpu-offload >> "%LOG%" 2>&1
echo [!time!] 2/3 bench 14B, 512-token prompt, 512 per pass
>> "%LOG%" echo === bench 14B prompt 512 batch 512 --gpu-offload
"%CUBE%" bench "%T%" --prompt 512 --tokens 2 --batch 512 --ctx 2048 --gpu-offload >> "%LOG%" 2>&1
echo [!time!] 3/3 cube chat 14B, your tools, prompt cache off
>> "%LOG%" echo === chat Config tools, prompt cache off
"%CUBE%" chat "%T%" --prompt "In one sentence, what is lossless compression?" --greedy --max-new 48 --tool-rounds 0 --draft auto --ctx 8192 --kv-cache-mb 0 >> "%LOG%" 2>&1
echo [!time!] done
findstr /C:"===" /C:"bit-identical" /C:"CHECK" /C:"prefill_ms" /C:"O " /C:"[round" /C:"tokens in" /C:"rror" "%LOG%"
:done
echo Log: %LOG%
if not defined CUBE_NOPAUSE pause
