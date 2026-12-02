@echo off
REM spec14b.bat - P3c: lossless output at more than lossless speed (speculative decoding).
REM The lossless Hermes-4-14B checks the guesses of a small draft model (Qwen3-0.6B, same tokenizer, on the GPU):
REM one weight pass of the 14B checks k guessed tokens at once. Greedy output must be IDENTICAL to the 14B alone (MATCH).
REM   1. deletes data\levels\vault_hermes14b_huff_q5 and _q8 (agreed: frees ~26 GB; q6 and q4 are kept)
REM   2. copies D:\models\vaults_parked\vault_hermes14b_huff to data\vaults\vault_hermes14b_huff (19.7 GB, ~3-4 min from
REM      the USB drive; skipped if already there) and checks every stream checksum of the copy (cube check)
REM   3. cube spec <14B lossless> <Qwen3-0.6B> --tokens 32 --k 4, then --k 8: the 14B alone (PLAIN), then with the draft
REM      (SPEC), the tokens compared one by one, tokens per 14B pass, share of guesses kept, decode speed-up
REM Time: ~20-25 min (each PLAIN run is ~3 min at ~5.8 s/token). Log: data\logs\spec14b_log.txt
setlocal EnableDelayedExpansion
cd /d "%~dp0..\.."
set "ROOT=%CD%\"
if not exist data\logs mkdir data\logs
set "LOG=%ROOT%data\logs\spec14b_log.txt"
set "CUBE=%ROOT%target\release\cube.exe"
set "SRC=D:\models\vaults_parked\vault_hermes14b_huff"
set "T=%ROOT%data\vaults\vault_hermes14b_huff"
set "D=%ROOT%data\vaults\vault_qwen3-0_6b_huff"
> "%LOG%" echo spec14b %date% %time%
if not exist "%CUBE%" (echo %CUBE% missing: run build.bat first & >> "%LOG%" echo no cube.exe & goto :done)
echo [%time%] 1/3 removing the q5 and q8 levels of the 14B
for %%L in (q5 q8) do (
  if exist "%ROOT%data\levels\vault_hermes14b_huff_%%L" (
    echo     deleting data\levels\vault_hermes14b_huff_%%L
    >> "%LOG%" echo deleted data\levels\vault_hermes14b_huff_%%L
    rmdir /s /q "%ROOT%data\levels\vault_hermes14b_huff_%%L"
  )
)
echo [%time%] 2/3 the lossless 14B on C:
if exist "%T%\vault.bin" (
  echo     already in data\vaults
) else (
  for /f %%F in ('powershell -NoProfile -Command "[math]::Floor((Get-PSDrive C).Free/1e9)"') do set FREE=%%F
  echo     !FREE! GB free on C:
  if !FREE! LSS 22 (echo     not enough room for 19.7 GB + 2 GB margin & >> "%LOG%" echo copy skipped: !FREE! GB free & goto :done)
  echo     copying 19.7 GB from D: ^(about 3-4 minutes^)
  robocopy "%SRC%" "%T%" /E /J /NP /NFL /NDL >> "%LOG%" 2>&1
  if !errorlevel! geq 8 (echo     copy FAILED, see the log & goto :done)
)
echo [%time%]     checking every stream checksum of the copy
>> "%LOG%" echo === check
"%CUBE%" check "%T%" >> "%LOG%" 2>&1
if !errorlevel! neq 0 (echo     the copy is damaged: checksum mismatch, see the log & goto :done)
echo [%time%] 3/3 speculative decoding, k=4 then k=8 ^(each: 14B alone, then with the draft^)
for %%K in (4 8) do (
  echo [!time!]   k=%%K
  >> "%LOG%" echo === spec k=%%K
  "%CUBE%" spec "%T%" "%D%" --tokens 32 --k %%K >> "%LOG%" 2>&1
)
:done
echo.
findstr /c:"deleted" /c:"vault OK" /c:"CORRUPT" /c:"=== spec" /c:"draft on" /c:"PLAIN" /c:"SPEC " /c:"speculative k=" /c:"speed-up" /c:"MATCH" /c:"error" /c:"skipped" "%LOG%"
echo full log: %LOG%
endlocal
if not defined CUBE_NOPAUSE pause
