@echo off
REM tree_bench.bat - wide-tree cost after the batched verify kernel (dot8_n: 8 tokens share each weight load).
REM   cube spec on the lossless 14B + Qwen3-1.7B draft, 48 tokens, k=8: PLAIN, chain, trees of width 2 and 3.
REM   Compare the "target N s" per run with tree_check_log.txt (before: width 3 cost ~6.6 s per pass vs ~5.3 s chain).
REM   Every run must print MATCH (output identical to the 14B alone).
REM Time: ~15 min. Log: data\logs\tree_bench_log.txt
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
echo [!time!] treecheck 14B (bit-identity of the tree pass)
>> "%LOG%" echo === treecheck 14B
"%CUBE%" treecheck "%T%" >> "%LOG%" 2>&1
echo [!time!] spec 14B + 1.7B, 48 tokens, k=8, trees 2,3 (~15 min)
>> "%LOG%" echo === spec 1.7B
"%CUBE%" spec "%T%" "%D%" --tokens 48 --k 8 --tree 2,3 >> "%LOG%" 2>&1
echo [!time!] done
findstr /C:"TREE CHECK" /C:"tok/s" /C:"MATCH" /C:"target" "%LOG%"
:done
echo Log: %LOG%
if not defined CUBE_NOPAUSE pause
