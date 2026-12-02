@echo off
REM vault_read_check.bat [vault hf_model_dir]
REM Proves tools\storage_optimizer\cube_vault.py (pure Python + numpy) reads every cube vault losslessly.
REM   no arguments: 1. pip install xxhash (checksums)   2. self-test: synthetic Hugging Face checkpoints of every
REM                 architecture the packer accepts -> cube pack -> compare bit for bit, flipped-bit control,
REM                 export -> re-pack identical      3. check every vault in data\vaults and data\test_vaults
REM                 (checksums; decode every tensor for vaults up to 3 GB)
REM   vault hf_model_dir: compare one vault with the checkpoint it was packed from, tensor by tensor.
REM Read-only on your vaults. Log: data\logs\vault_read_check_log.txt
setlocal EnableDelayedExpansion
cd /d "%~dp0..\.."
set "ROOT=%CD%\"
if not exist data\logs mkdir data\logs
set "LOG=%ROOT%data\logs\vault_read_check_log.txt"
if not defined PY set "PY=py -3"
set "CV=%ROOT%tools\storage_optimizer\cube_vault.py"
set "CUBE=%ROOT%target\release\cube.exe"
> "%LOG%" echo vault_read_check %date% %time%
set FAILS=0
if not "%~2"=="" goto :one
echo [%time%] 1/3 xxhash for the checksums
%PY% -m pip install --quiet --disable-pip-version-check xxhash >> "%LOG%" 2>&1
%PY% -c "import xxhash,numpy;print('xxhash',xxhash.VERSION,'numpy',numpy.__version__)" >> "%LOG%" 2>&1
if !errorlevel! neq 0 echo     xxhash missing: checksums will be reported as not checked
echo [%time%] 2/3 self-test (synthetic checkpoints of every supported architecture)
if not exist "%CUBE%" (
  echo     %CUBE% missing: run build.bat first
  >> "%LOG%" echo self-test SKIPPED: no cube.exe
  set /a FAILS+=1
) else (
  >> "%LOG%" echo === self-test
  %PY% "%ROOT%tools\storage_optimizer\test_cube_vault.py" --cube "%CUBE%" >> "%LOG%" 2>&1
  if !errorlevel! neq 0 set /a FAILS+=1
)
echo [%time%] 3/3 your vaults
for %%D in (data\vaults data\test_vaults) do (
  if exist "%%D" for /d %%V in ("%%D\*") do (
    if exist "%%V\vault.cv8" (set OKV=1) else if exist "%%V\vault.idx" (set OKV=1) else (set OKV=0)
    if !OKV!==1 (
      echo     %%V
      >> "%LOG%" echo === %%V
      %PY% "%CV%" check "%%V" --decode --decode-max-gb 3 >> "%LOG%" 2>&1
      if !errorlevel! neq 0 set /a FAILS+=1
    )
  )
)
goto :done
:one
echo [%time%] compare %1 with %2
>> "%LOG%" echo === compare %1 %2
%PY% -m pip install --quiet --disable-pip-version-check xxhash >> "%LOG%" 2>&1
%PY% "%CV%" compare "%~1" "%~2" >> "%LOG%" 2>&1
if !errorlevel! neq 0 set /a FAILS+=1
:done
>> "%LOG%" echo RESULT: !FAILS! failing step(s)
echo.
findstr /c:"  PASS " /c:"  FAIL " /c:"TEST " /c:"CHECK " /c:"COMPARE " /c:"layout " /c:"decode " /c:"error" /c:"Traceback" /c:"RESULT" "%LOG%"
echo full log: %LOG%
endlocal
if not defined CUBE_NOPAUSE pause
