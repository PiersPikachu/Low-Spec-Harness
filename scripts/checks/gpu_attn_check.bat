@echo off
REM gpu_attn_check.bat - attention on the GPU too, with the matrix offload (every pass: prompts, plain decoding, trees).
REM   1. cube offloadcheck Qwen3-0.6B: GPU products + attention vs the CPU engine (logits relL2, greedy tokens)
REM   2. cube treecheck Qwen3-0.6B --gpu-offload: tree pass == plain passes bit for bit on the GPU path
REM   3. cube spec 14B + 1.7B --gpu-offload, tree w=3 24 nodes: MATCH, seconds per pass (before: 5.83 s)
REM   4. cube chat 14B, your tools (3389-token prompt), thinking, 1 tool round: "[round: ...]" prompt time
REM      (before: 541.6 s with attention on the CPU; 0.495 tok/s decode at that context)
REM Time: ~20 min. Log: data\logs\gpu_attn_check_log.txt
setlocal EnableDelayedExpansion
cd /d "%~dp0..\.."
set "ROOT=%CD%\"
if not exist data\logs mkdir data\logs
set "LOG=%ROOT%data\logs\gpu_attn_check_log.txt"
set "CUBE=%ROOT%target\release\cube.exe"
set "S=%ROOT%data\vaults\vault_qwen3-0_6b_huff"
set "T=%ROOT%data\vaults\vault_hermes14b_huff"
set "D=%ROOT%data\vaults\vault_qwen3-1_7b_huff"
> "%LOG%" echo gpu_attn_check %date% %time%
if not exist "%CUBE%" (echo %CUBE% missing: run build.bat first & >> "%LOG%" echo no cube.exe & goto :done)
echo [!time!] 1/4 offloadcheck Qwen3-0.6B
>> "%LOG%" echo === offloadcheck 0.6B
"%CUBE%" offloadcheck "%S%" >> "%LOG%" 2>&1
echo [!time!] 2/4 treecheck Qwen3-0.6B on the GPU path
>> "%LOG%" echo === treecheck 0.6B --gpu-offload
"%CUBE%" treecheck "%S%" --gpu-offload >> "%LOG%" 2>&1
echo [!time!] 3/4 spec 14B + 1.7B, tree w=3 24 nodes, GPU products + attention (~6 min)
>> "%LOG%" echo === spec 14B --gpu-offload
"%CUBE%" spec "%T%" "%D%" --tokens 48 --k 8 --tree 3 --tree-budget 24 --gpu-offload >> "%LOG%" 2>&1
echo [!time!] 4/4 cube chat 14B, your tools, 1 tool round (~8 min)
>> "%LOG%" echo === chat Config tools, 1 tool round
"%CUBE%" chat "%T%" --prompt "In one sentence, what is lossless compression?" --max-new 160 --tool-rounds 1 --draft auto --ctx 8192 >> "%LOG%" 2>&1
echo [!time!] done
findstr /C:"===" /C:"relL2" /C:"identical" /C:"CHECK" /C:"tok/s" /C:"per target pass" /C:"MATCH" /C:"offload:" /C:"[round" /C:"tokens in" /C:"rror" "%LOG%"
:done
echo Log: %LOG%
if not defined CUBE_NOPAUSE pause
