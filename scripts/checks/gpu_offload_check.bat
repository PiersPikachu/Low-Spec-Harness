@echo off
REM gpu_offload_check.bat - dense layers' matrix products on the GPU while the layers stream (--gpu-offload).
REM   1. cube offloadcheck Qwen3-0.6B: GPU products vs the CPU engine - logits relL2 (expect ~1e-6), greedy tokens
REM   2. cube treecheck Qwen3-0.6B --gpu-offload: a tree pass must equal plain passes bit for bit ON the GPU path
REM      (each token's GPU result must not depend on how many tokens share a launch)
REM   3. cube bench 14B, 256-token prompt, 64 and 128 per pass, --gpu-offload (CPU before: 50.9 s / 49.4 s)
REM   4. cube spec 14B + 1.7B --gpu-offload, k=8, tree w=3 24 nodes: MATCH, seconds per pass (CPU before: 7.37 s)
REM Time: ~15 min. Log: data\logs\gpu_offload_check_log.txt
setlocal EnableDelayedExpansion
cd /d "%~dp0..\.."
set "ROOT=%CD%\"
if not exist data\logs mkdir data\logs
set "LOG=%ROOT%data\logs\gpu_offload_check_log.txt"
set "CUBE=%ROOT%target\release\cube.exe"
set "S=%ROOT%data\vaults\vault_qwen3-0_6b_huff"
set "T=%ROOT%data\vaults\vault_hermes14b_huff"
set "D=%ROOT%data\vaults\vault_qwen3-1_7b_huff"
> "%LOG%" echo gpu_offload_check %date% %time%
if not exist "%CUBE%" (echo %CUBE% missing: run build.bat first & >> "%LOG%" echo no cube.exe & goto :done)
echo [!time!] 1/4 offloadcheck Qwen3-0.6B
>> "%LOG%" echo === offloadcheck 0.6B
"%CUBE%" offloadcheck "%S%" >> "%LOG%" 2>&1
echo [!time!] 2/4 treecheck Qwen3-0.6B on the GPU path
>> "%LOG%" echo === treecheck 0.6B --gpu-offload
"%CUBE%" treecheck "%S%" --gpu-offload >> "%LOG%" 2>&1
for %%B in (64 128) do (
  echo [!time!] 3/4 bench 14B, 256-token prompt, %%B per pass, GPU products
  >> "%LOG%" echo === bench 14B prompt 256 batch %%B --gpu-offload
  "%CUBE%" bench "%T%" --prompt 256 --tokens 4 --batch %%B --gpu-offload >> "%LOG%" 2>&1
)
echo [!time!] 4/4 spec 14B + 1.7B, GPU products, tree w=3 24 nodes (~8 min)
>> "%LOG%" echo === spec 14B --gpu-offload
"%CUBE%" spec "%T%" "%D%" --tokens 48 --k 8 --tree 3 --tree-budget 24 --gpu-offload >> "%LOG%" 2>&1
echo [!time!] done
findstr /C:"===" /C:"relL2" /C:"identical" /C:"CHECK" /C:"prefill_ms" /C:"O " /C:"tok/s" /C:"per target pass" /C:"MATCH" /C:"offload:" /C:"rror" "%LOG%"
:done
echo Log: %LOG%
if not defined CUBE_NOPAUSE pause
