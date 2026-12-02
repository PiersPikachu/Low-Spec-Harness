@echo off
REM level_check.bat [lossless vault] - P1: size levels (q8 / q6 / q5 / q4) made from a lossless vault, then checked:
REM   1. cube level <vault> <tmp\qN> --level qN    every weight's error checked against its bound while encoding
REM   2. cube check --decode                        checksums + every matrix decodes
REM   3. cube_vault.py compare qN <lossless vault>  Python: lossless tensors bit-identical, lossy ones |error| <= scale/2
REM   4. sizes and per-level error (relative RMS error of the matrices) from the vault's own record
REM   5. vault_read_check self-test (synthetic checkpoints incl. levels, flipped-bit controls)
REM Default vault: data\vaults\vault_qwen3-0_6b_huff. The level copies go to %TEMP%\cube_level_check and are removed
REM when every step passes (kept for inspection otherwise). The engine runs levels from P2 on. Log: data\logs\level_check_log.txt
setlocal EnableDelayedExpansion
cd /d "%~dp0..\.."
set "ROOT=%CD%\"
if not exist data\logs mkdir data\logs
set "LOG=%ROOT%data\logs\level_check_log.txt"
if not defined PY set "PY=py -3"
set "CUBE=%ROOT%target\release\cube.exe"
set "SRC=%~1"
if "%SRC%"=="" set "SRC=%ROOT%data\vaults\vault_qwen3-0_6b_huff"
set "W=%TEMP%\cube_level_check"
set FAILS=0
> "%LOG%" echo level_check %date% %time%  source %SRC%
if not exist "%CUBE%" (echo %CUBE% missing: run build.bat first & >> "%LOG%" echo no cube.exe & set FAILS=1 & goto :done)
if exist "%W%" rmdir /s /q "%W%"
mkdir "%W%"
%PY% -m pip install --quiet --disable-pip-version-check xxhash >> "%LOG%" 2>&1
for %%L in (q8 q6 q5 q4) do (
  echo [!time!] %%L: cube level, check --decode, compare
  >> "%LOG%" echo === %%L
  "%CUBE%" level "%SRC%" "%W%\%%L" --level %%L >> "%LOG%" 2>&1
  if !errorlevel! neq 0 (set /a FAILS+=1) else (
    "%CUBE%" check "%W%\%%L" --decode >> "%LOG%" 2>&1
    if !errorlevel! neq 0 set /a FAILS+=1
    %PY% "%ROOT%tools\storage_optimizer\cube_vault.py" compare "%W%\%%L" "%SRC%" >> "%LOG%" 2>&1
    if !errorlevel! neq 0 set /a FAILS+=1
  )
)
echo [%time%] self-test
>> "%LOG%" echo === self-test
%PY% "%ROOT%tools\storage_optimizer\test_cube_vault.py" --cube "%CUBE%" >> "%LOG%" 2>&1
if !errorlevel! neq 0 set /a FAILS+=1
if !FAILS!==0 rmdir /s /q "%W%"
:done
>> "%LOG%" echo RESULT: !FAILS! failing step(s)
echo.
findstr /c:"=== q" /c:"level q" /c:"vault OK" /c:"CORRUPT" /c:"level   " /c:"compare   " /c:"COMPARE " /c:"TEST " /c:"error" /c:"Traceback" /c:"RESULT" "%LOG%"
echo full log: %LOG%
endlocal
if not defined CUBE_NOPAUSE pause
