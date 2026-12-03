@echo off
REM tree_bench.bat - draft trees on the lossless 14B + Qwen3-1.7B draft (GPU), 48 tokens, k=8.
REM Best-first trees, every branch at most k=8 deep (as in the 5.80 tokens/pass run; uncapped gave 3.22).
REM   1. greedy: w=3 with 16, 24 and 31 nodes                              - must print MATCH
REM   2. temp 0.7, seed 7: w=3, 24 nodes, "match" (must print MATCH) and "rrs"
REM   3. the app path: cube chat with your Config but --draft auto --ctx 4096 (your Config has draft none and ctx 40960:
REM      40960 tokens of KV for the 14B is ~13.4 GB of RAM) - the banner must name the draft, the stats line the tree
REM Every spec run starts with the 14B alone (PLAIN, ~2.7 min). Time: ~20 min. Log: data\logs\tree_bench_log.txt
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
echo [!time!] 1/3 greedy, best-first trees w=3: 16, 24, 31 nodes
>> "%LOG%" echo === greedy budgets
"%CUBE%" spec "%T%" "%D%" --tokens 48 --k 8 --tree 3 --tree-budget 16,24,31 >> "%LOG%" 2>&1
echo [!time!] 2/3 temp 0.7: match and rrs, w=3, 24 nodes
>> "%LOG%" echo === temp 0.7
"%CUBE%" spec "%T%" "%D%" --tokens 48 --k 8 --temp 0.7 --seed 7 --tree 3 --tree-budget 24 --tree-verify match,rrs >> "%LOG%" 2>&1
echo [!time!] 3/3 the app path: cube chat --draft auto --ctx 4096, 48 tokens
>> "%LOG%" echo === cube chat (app path)
"%CUBE%" chat "%T%" --prompt "In one sentence, what is lossless compression?" --max-new 48 --draft auto --ctx 4096 >> "%LOG%" 2>&1
echo [!time!] done
findstr /C:"===" /C:"tok/s" /C:"per target pass" /C:"MATCH" /C:"speculative decoding" /C:"rror" "%LOG%"
:done
echo Log: %LOG%
if not defined CUBE_NOPAUSE pause
