@echo off
REM tree_bench.bat - tree speculative decoding on the lossless 14B + Qwen3-1.7B draft (GPU), 48 tokens, k=8.
REM   1. greedy: static trees w=2,3 (chain + side leaves)            - must print MATCH
REM   2. greedy: dynamic best-first trees w=2,3, budget 24 nodes      - must print MATCH
REM   3. sampled (temp 0.7, seed 7): static w=3 "match" (same draws as the 14B alone) - must print MATCH
REM   4. sampled (temp 0.7): rrs w=3 static and budget 24 (multi-candidate rejection sampling; exact in distribution,
REM      tested in the container with --dist) - compare tokens per pass with the chain line of the same run
REM Every run starts with the 14B alone (PLAIN, ~2.5 min). Time: ~30 min. Log: data\logs\tree_bench_log.txt
setlocal EnableDelayedExpansion
cd /d "%~dp0..\.."
set "ROOT=%CD%\"
if not exist data\logs mkdir data\logs
set "LOG=%ROOT%data\logs\tree_bench_log.txt"
set "CUBE=%ROOT%target\release\cube.exe"
set "T=%ROOT%data\vaults\vault_hermes14b_huff"
set "D=%ROOT%data\vaults\vault_qwen3-1_7b_huff"
> "%LOG%" echo tree_bench %date% %time%
if not exist "%CUBE%" (echo %CUBE% missing: run build.bat first & >> "%LOG%" echo no cube.exe & goto :done)
if not exist "%T%\vault.bin" (echo %T% missing & >> "%LOG%" echo no 14B vault & goto :done)
if not exist "%D%\vault.cv8" (echo %D% missing: run draft_check.bat first & >> "%LOG%" echo no 1.7B vault & goto :done)
set "S="%CUBE%" spec "%T%" "%D%" --tokens 48 --k 8"
echo [!time!] 1/5 greedy, static trees w=2,3
>> "%LOG%" echo === greedy static
%S% --tree 2,3 >> "%LOG%" 2>&1
echo [!time!] 2/5 greedy, dynamic trees w=2,3 budget 24
>> "%LOG%" echo === greedy dynamic budget 24
%S% --tree 2,3 --tree-budget 24 >> "%LOG%" 2>&1
echo [!time!] 3/5 temp 0.7, static w=3 match
>> "%LOG%" echo === temp 0.7 match
%S% --temp 0.7 --seed 7 --tree 3 >> "%LOG%" 2>&1
echo [!time!] 4/5 temp 0.7, static w=3 rrs
>> "%LOG%" echo === temp 0.7 rrs static
%S% --temp 0.7 --seed 7 --tree 3 --tree-verify rrs >> "%LOG%" 2>&1
echo [!time!] 5/5 temp 0.7, rrs w=3 budget 24
>> "%LOG%" echo === temp 0.7 rrs budget 24
%S% --temp 0.7 --seed 7 --tree 3 --tree-budget 24 --tree-verify rrs >> "%LOG%" 2>&1
echo [!time!] done
findstr /C:"===" /C:"tok/s" /C:"per target pass" /C:"MATCH" /C:"rror" "%LOG%"
:done
echo Log: %LOG%
if not defined CUBE_NOPAUSE pause
