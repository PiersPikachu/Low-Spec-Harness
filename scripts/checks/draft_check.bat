@echo off
REM draft_check.bat - which draft makes the lossless 14B fastest (output stays identical either way).
REM   1. downloads Qwen/Qwen3-1.7B to D:\models\Qwen3-1.7B (~3.4 GB, skipped if there) and packs it lossless into
REM      data\vaults\vault_qwen3-1_7b_huff (~2.3 GB on C:)
REM   2. cube draftcheck: on 512 tokens of fixed text, how often the 14B's next token is in each draft's top 1/2/3/4:
REM      Qwen3-0.6B, Qwen3-1.7B, and the 14B's own q6 and q4 levels (for reference: they do not fit RAM/VRAM as drafts yet)
REM      top1 = chain acceptance; top2-4 = what a tree of 2-4 candidates per position would catch
REM   3. cube spec 14B + Qwen3-1.7B draft (GPU), k=4 and k=8: real speed, greedy output compared token by token (MATCH)
REM Time: download + ~25 min. Log: data\logs\draft_check_log.txt
setlocal EnableDelayedExpansion
cd /d "%~dp0..\.."
set "ROOT=%CD%\"
if not exist data\logs mkdir data\logs
set "LOG=%ROOT%data\logs\draft_check_log.txt"
if not defined PY set "PY=py -3"
set "CUBE=%ROOT%target\release\cube.exe"
set "T=%ROOT%data\vaults\vault_hermes14b_huff"
set "D06=%ROOT%data\vaults\vault_qwen3-0_6b_huff"
set "D17=%ROOT%data\vaults\vault_qwen3-1_7b_huff"
set "HF17=D:\models\Qwen3-1.7B"
> "%LOG%" echo draft_check %date% %time%
if not exist "%CUBE%" (echo %CUBE% missing: run build.bat first & >> "%LOG%" echo no cube.exe & goto :done)
if not exist "%T%\vault.bin" (echo %T% missing: run spec14b.bat first & goto :done)
echo [%time%] 1/3 Qwen3-1.7B
if not exist "%D17%\vault.cv8" (
  echo     downloading to %HF17% ^(about 3.4 GB^)
  >> "%LOG%" echo === download
  %PY% "%ROOT%tools\hf_download.py" Qwen/Qwen3-1.7B "%HF17%" >> "%LOG%" 2>&1
  if !errorlevel! neq 0 (echo     download FAILED, see the log & goto :done)
  echo     packing lossless into data\vaults
  >> "%LOG%" echo === pack
  "%CUBE%" pack "%HF17%" "%D17%" >> "%LOG%" 2>&1
  if !errorlevel! neq 0 (echo     pack FAILED, see the log & goto :done)
) else (
  echo     already packed
)
echo [%time%] 2/3 draftcheck ^(the 14B once over 512 tokens, then each draft^)
set "DR="%D06%" "%D17%""
for %%L in (q6 q4) do if exist "%ROOT%data\levels\vault_hermes14b_huff_%%L\vault.cv8" set "DR=!DR! "%ROOT%data\levels\vault_hermes14b_huff_%%L""
>> "%LOG%" echo === draftcheck
"%CUBE%" draftcheck "%T%" !DR! --tokens 512 --chunk 256 >> "%LOG%" 2>&1
echo [%time%] 3/3 speculative decoding with Qwen3-1.7B, k=4 then k=8
for %%K in (4 8) do (
  echo [!time!]   k=%%K
  >> "%LOG%" echo === spec 1.7B k=%%K
  "%CUBE%" spec "%T%" "%D17%" --tokens 32 --k %%K >> "%LOG%" 2>&1
)
:done
echo.
findstr /c:"downloaded" /c:"packed " /c:"DRAFT " /c:"=== spec" /c:"draft on" /c:"PLAIN" /c:"SPEC " /c:"speculative k=" /c:"speed-up" /c:"MATCH" /c:"error" /c:"time " "%LOG%"
echo full log: %LOG%
endlocal
if not defined CUBE_NOPAUSE pause
