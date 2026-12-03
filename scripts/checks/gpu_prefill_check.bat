@echo off
REM gpu_prefill_check.bat - prompts: tiled kernel on the once-decoded matrix (64 tokens per launch, 32 rows sharing each
REM column load); copies to VRAM from page-locked RAM (direct DMA).
REM   1. cube kvcheck Qwen3-0.6B --gpu-offload: 40-token pass (tiled kernel) vs 30 + 10 (fused kernel) - logits must be
REM      bit-identical
REM   2. cube bench 14B --gpu-offload, 512-token prompt, 512 per pass (before: 27.4 s, products 22.1 s)
REM   3. cube bench 14B --gpu-offload decode, 1000 and 7000 MB in RAM (before: 7.14 / 5.45 s per token; the "O" line's
REM      GB uploaded / seconds was ~6 GB/s, now page-locked)
REM Time: ~6 min. Log: data\logs\gpu_prefill_check_log.txt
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
for %%R in (1000 7000) do (
  echo [!time!] 3/3 bench 14B decode, %%R MB pinned
  >> "%LOG%" echo === bench 14B decode resident %%R MB --gpu-offload
  "%CUBE%" bench "%T%" --prompt 8 --tokens 6 --resident-mb %%R --ctx 2048 --gpu-offload >> "%LOG%" 2>&1
)
echo [!time!] done
findstr /C:"===" /C:"bit-identical" /C:"CHECK" /C:"pinned_MB" /C:"prefill_ms" /C:"comp_ms" /C:"O " /C:"rror" "%LOG%"
:done
echo Log: %LOG%
if not defined CUBE_NOPAUSE pause
