@echo off
REM gpu_prefill_check.bat - prompts through the matrix offload: each matrix decoded once into bf16 in VRAM, then every
REM token of the pass multiplied against it (33+ tokens; trees and decoding keep the fused kernel, same bits).
REM   1. cube kvcheck Qwen3-0.6B --gpu-offload: a 40-token pass (decoded-once kernel) vs 30 + 10 (fused kernel) -
REM      logits must be bit-identical (that is what keeps saved prompt caches and trees exact)
REM   2. cube bench 14B --gpu-offload, 512-token prompt at 128, 256, 512 tokens per pass
REM      (before, fused kernel: 256 tokens at 128 per pass 23.5 s = 10.9 tok/s)
REM   3. decode speed vs weights held in RAM: cube bench 14B --gpu-offload, 6 tokens, 1000 / 4000 / 7000 MB pinned
REM      (is a pass bound by the SSD? then every GB kept in RAM saves ~0.36 s per pass at 2.8 GB/s)
REM Time: ~12 min. Log: data\logs\gpu_prefill_check_log.txt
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
for %%B in (128 256 512) do (
  echo [!time!] 2/3 bench 14B, 512-token prompt, %%B per pass
  >> "%LOG%" echo === bench 14B prompt 512 batch %%B --gpu-offload
  "%CUBE%" bench "%T%" --prompt 512 --tokens 2 --batch %%B --ctx 2048 --gpu-offload >> "%LOG%" 2>&1
)
for %%R in (1000 4000 7000) do (
  echo [!time!] 3/3 bench 14B decode, %%R MB pinned
  >> "%LOG%" echo === bench 14B decode resident %%R MB --gpu-offload
  "%CUBE%" bench "%T%" --prompt 8 --tokens 6 --resident-mb %%R --ctx 2048 --gpu-offload >> "%LOG%" 2>&1
)
echo [!time!] done
findstr /C:"===" /C:"bit-identical" /C:"CHECK" /C:"pinned_MB" /C:"prefill_ms" /C:"comp_ms" /C:"O " /C:"rror" "%LOG%"
:done
echo Log: %LOG%
if not defined CUBE_NOPAUSE pause
