@echo off
REM tree_check.bat - tree verification for lossless speculative decoding (output identical to the lossless 14B).
REM   1. cube treecheck on Qwen3-0.6B and on the lossless 14B: a tree pass must give bit-identical logits to plain passes
REM      along every branch, and the cache must continue exactly after keeping one branch
REM   2. cube spec 14B + draft, 64 tokens, k=8: the 14B alone (PLAIN), the chain (SPEC), then trees of width 2 and 3
REM      (the draft's 2nd/3rd candidates at each depth as side branches, checked in the same 14B pass); every run compared
REM      token by token with PLAIN (MATCH). Drafts: Qwen3-0.6B, then Qwen3-1.7B (both on the GPU).
REM Time: ~30 min (PLAIN 64 tokens is ~5.5 min per draft). Log: data\logs\tree_check_log.txt
setlocal EnableDelayedExpansion
cd /d "%~dp0..\.."
set "ROOT=%CD%\"
if not exist data\logs mkdir data\logs
set "LOG=%ROOT%data\logs\tree_check_log.txt"
set "CUBE=%ROOT%target\release\cube.exe"
set "T=%ROOT%data\vaults\vault_hermes14b_huff"
> "%LOG%" echo tree_check %date% %time%
if not exist "%CUBE%" (echo %CUBE% missing: run build.bat first & >> "%LOG%" echo no cube.exe & goto :done)
if not exist "%T%\vault.bin" (echo %T% missing: run spec14b.bat first & goto :done)
echo [%time%] 1/2 treecheck
for %%V in ("%ROOT%data\vaults\vault_qwen3-0_6b_huff" "%T%") do (
  >> "%LOG%" echo === treecheck %%~nxV
  "%CUBE%" treecheck %%V >> "%LOG%" 2>&1
)
echo [%time%] 2/2 chain vs trees ^(64 tokens, k=8^)
for %%D in (vault_qwen3-0_6b_huff vault_qwen3-1_7b_huff) do (
  if exist "%ROOT%data\vaults\%%D\vault.cv8" (
    echo [!time!]   draft %%D
    >> "%LOG%" echo === spec %%D
    "%CUBE%" spec "%T%" "%ROOT%data\vaults\%%D" --tokens 64 --k 8 --tree 2,3 >> "%LOG%" 2>&1
  )
)
:done
echo.
findstr /c:"=== " /c:"TREE CHECK" /c:"DIFFERENT" /c:"draft on" /c:"PLAIN" /c:"SPEC " /c:"TREE w" /c:"speculative k=" /c:"tree w=" /c:"speed-up" /c:"MATCH" /c:"error" "%LOG%"
echo full log: %LOG%
endlocal
if not defined CUBE_NOPAUSE pause
