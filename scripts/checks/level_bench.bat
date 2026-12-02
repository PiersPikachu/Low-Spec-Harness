@echo off
REM level_bench.bat - P2: CPU speed of the size levels on this machine, against lossless.
REM For each source vault (Qwen3-0.6B, and the 14B's first 3 layers if present) it makes q8 and q4 copies with
REM cube level, then runs cube bench (64 tokens, --resident-mb auto: what the app pins) on lossless, q8 and q4.
REM The 3-layer 14B (vault_hermes14b_mini3_huff) shows the per-layer cost of the full 14B: x 40/3 for its 40 layers.
REM Copies go to %TEMP%\cube_level_bench and are removed at the end. Log: data\logs\level_bench_log.txt
setlocal EnableDelayedExpansion
cd /d "%~dp0..\.."
set "ROOT=%CD%\"
if not exist data\logs mkdir data\logs
set "LOG=%ROOT%data\logs\level_bench_log.txt"
set "CUBE=%ROOT%target\release\cube.exe"
set "W=%TEMP%\cube_level_bench"
> "%LOG%" echo level_bench %date% %time%
if not exist "%CUBE%" (echo %CUBE% missing: run build.bat first & >> "%LOG%" echo no cube.exe & goto :done)
if exist "%W%" rmdir /s /q "%W%"
mkdir "%W%"
for %%V in (vault_qwen3-0_6b_huff vault_hermes14b_mini3_huff) do (
  if exist "%ROOT%data\vaults\%%V" (
    echo [!time!] %%V: making q8 and q4
    >> "%LOG%" echo ===== %%V
    "%CUBE%" level "%ROOT%data\vaults\%%V" "%W%\%%V_q8" --level q8 >> "%LOG%" 2>&1
    "%CUBE%" level "%ROOT%data\vaults\%%V" "%W%\%%V_q4" --level q4 >> "%LOG%" 2>&1
    for %%L in (lossless q8 q4) do (
      if "%%L"=="lossless" (set "VP=%ROOT%data\vaults\%%V") else (set "VP=%W%\%%V_%%L")
      echo [!time!]   bench %%L
      >> "%LOG%" echo === %%V %%L
      "%CUBE%" bench "!VP!" --tokens 64 --resident-mb auto >> "%LOG%" 2>&1
    )
  ) else (
    echo     %%V not in data\vaults: skipped
  )
)
rmdir /s /q "%W%"
:done
echo.
findstr /c:"=====" /c:"=== " /c:"level q" /c:"BENCH" /c:"S prompt" /c:"error" "%LOG%"
echo full log: %LOG%
endlocal
if not defined CUBE_NOPAUSE pause
