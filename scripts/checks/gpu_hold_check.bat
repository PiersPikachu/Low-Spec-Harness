@echo off
REM gpu_hold_check.bat - layers kept resident in VRAM next to the GPU matrix offload (Config gpu_hold).
REM 1. Qwen3-0.6B: every layer held vs none - prompt logits and greedy tokens must be bit-identical, and fewer bytes read.
REM 2. 14B + 1.7B draft, tree w=3 24 nodes, GPU products: no layers held, then gpu_hold auto (fills the VRAM the draft
REM    leaves, keeps 400 MB + attention spare). Same tokens expected; compare s per pass, tok/s and MB read per pass.
REM Close other GPU apps first. Time: ~20 min. Log: data\logs\gpu_hold_check_log.txt
setlocal EnableDelayedExpansion
cd /d "%~dp0..\.."
set "ROOT=%CD%\"
if not exist data\logs mkdir data\logs
set "LOG=%ROOT%data\logs\gpu_hold_check_log.txt"
set "CUBE=%ROOT%target\release\cube.exe"
set "S=%ROOT%data\vaults\vault_qwen3-0_6b_huff"
set "T=%ROOT%data\vaults\vault_hermes14b_huff"
set "D=%ROOT%data\vaults\vault_qwen3-1_7b_huff"
> "%LOG%" echo gpu_hold_check %date% %time%
if not exist "%CUBE%" (echo %CUBE% missing: run build.bat first & >> "%LOG%" echo no cube.exe & goto :done)
echo [!time!] 1/3 offloadcheck Qwen3-0.6B, all layers resident in VRAM vs none
>> "%LOG%" echo === offloadcheck 0.6B --gpu-offload --hold auto
"%CUBE%" offloadcheck "%S%" --gpu-offload --hold auto >> "%LOG%" 2>&1
echo [!time!] 2/3 spec 14B + 1.7B, GPU products, no layers held (~8 min)
>> "%LOG%" echo === spec 14B --gpu-offload, hold none
"%CUBE%" spec "%T%" "%D%" --tokens 48 --k 8 --tree 3 --tree-budget 24 --gpu-offload >> "%LOG%" 2>&1
echo [!time!] 3/3 spec 14B + 1.7B, GPU products, layers held in VRAM (auto) (~8 min)
>> "%LOG%" echo === spec 14B --gpu-offload --hold auto
"%CUBE%" spec "%T%" "%D%" --tokens 48 --k 8 --tree 3 --tree-budget 24 --gpu-offload --hold auto >> "%LOG%" 2>&1
echo [!time!] done
findstr /C:"===" /C:"relL2" /C:"identical" /C:"held" /C:"resident" /C:"CHECK" /C:"tok/s" /C:"per target pass" /C:"MATCH" /C:"draft on" /C:"target:" /C:"rror" "%LOG%"
:done
echo Log: %LOG%
if not defined CUBE_NOPAUSE pause
