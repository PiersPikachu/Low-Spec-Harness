@echo off
rem keel_recall.bat [VAULT [HEAD_DIM [CONTEXTS]]] - KEEL's query-hidden recall test on real vaults, in this engine.
rem   Double-click (no arguments): gpt-oss-20b, then Qwen4-35B-A3B. The gpt-oss vault is copied from
rem   D:\models\vault_gpt-oss-20b_mxf2 to data\vaults first if it is not there (the USB drive is too slow to stream from).
rem   With VAULT: that vault only. HEAD_DIM defaults to 256 for Qwen4 vaults, 64 otherwise. CONTEXTS defaults to 24.
rem   The KV codec is simulated inside the CPU engine's cache (crates\cube-engine\src\keel.rs); the test is
rem   tools\keel\recall_engine.py (same seeds and facts as Desktop\AI\Compression\keel.py). Per vault:
rem     0/1 keelcheck preflight: spec 0,0 must leave the logits bit-identical, REWIND must be exact (a few minutes)
rem     1/1 the recall ladder: every config over CONTEXTS contexts x 6 facts
rem   Env: KEEL_SPECS (default off,16_4,8_4,4_4,4_3,3_3,2_2)
rem        KEEL_RESULTS (default ..\..\Compression\keel_target_results.txt, else data\logs\keel_recall_results.txt)
rem        KEEL_WIKITEXT (default ..\..\Compression\models\wikitext2_test.parquet)
rem        KEEL_EXTRA (extra recall_engine.py arguments, e.g. --gpu)
rem   Log: data\logs\keel_recall_log.txt. CUBE_NOPAUSE=1 skips the final pause.
setlocal
cd /d "%~dp0..\.."
set "ROOT=%CD%\"
if not exist data\logs mkdir data\logs
set "LOG=%ROOT%data\logs\keel_recall_log.txt"
set "CTXS=%~3"
if "%CTXS%"=="" set "CTXS=24"
if "%KEEL_SPECS%"=="" set "KEEL_SPECS=off,16_4,8_4,4_4,4_3,3_3,2_2"
if "%KEEL_RESULTS%"=="" if exist "%ROOT%..\..\Compression" set "KEEL_RESULTS=%ROOT%..\..\Compression\keel_target_results.txt"
if "%KEEL_RESULTS%"=="" set "KEEL_RESULTS=%ROOT%data\logs\keel_recall_results.txt"
if "%KEEL_WIKITEXT%"=="" set "KEEL_WIKITEXT=%ROOT%..\..\Compression\models\wikitext2_test.parquet"
set "PY=python"
where py >nul 2>nul
if not errorlevel 1 set "PY=py -3"
echo keel_recall [%*] contexts=%CTXS% specs=%KEEL_SPECS%  (%DATE% %TIME%) >> "%LOG%"

if not exist "%KEEL_WIKITEXT%" (
  call :err "no WikiText parquet at %KEEL_WIKITEXT% - set KEEL_WIKITEXT"
  goto :fail
)
echo Building cube.exe and keelcheck (quick when nothing changed) ...
cargo build --release -p cube-cli >> "%LOG%" 2>&1
if errorlevel 1 (
  call :err "build of cube-cli failed - see %LOG%"
  goto :fail
)
cargo build --release -p cube-engine --example keelcheck >> "%LOG%" 2>&1
if errorlevel 1 (
  call :err "build of keelcheck failed - see %LOG%"
  goto :fail
)
%PY% -c "import numpy, pyarrow, tokenizers" 2>nul
if errorlevel 1 (
  echo installing numpy, pyarrow, tokenizers for %PY% ...
  %PY% -m pip install numpy pyarrow tokenizers >> "%LOG%" 2>&1
)

if not "%~1"=="" (
  call :one "%~1" "%~2"
  if errorlevel 1 goto :fail
  goto :done
)
rem no arguments: both target models
set "GPTOSS=%ROOT%data\vaults\vault_gpt-oss-20b_mxf2"
if not exist "%GPTOSS%\vault.bin" if not exist "%GPTOSS%\vault.cv8" (
  echo copying the gpt-oss-20b vault from D:\models to data\vaults - a few minutes from the USB drive ...
  echo copying D:\models\vault_gpt-oss-20b_mxf2 to %GPTOSS% >> "%LOG%"
  robocopy "D:\models\vault_gpt-oss-20b_mxf2" "%GPTOSS%" /E /NFL /NDL /NJH /NP >> "%LOG%" 2>&1
  if errorlevel 8 (
    call :err "copy of the gpt-oss vault failed - see %LOG%"
    goto :fail
  )
)
call :one "%GPTOSS%" 64
if errorlevel 1 goto :fail
call :one "%ROOT%data\vaults\vault_qwen4-35b-a3b-mlx-4bit_huff" 256
if errorlevel 1 goto :fail
goto :done

rem :one VAULT [HEAD_DIM] - preflight + recall ladder on one vault
:one
set "VAULT=%~1"
set "HD=%~2"
if "%HD%"=="" (
  echo %VAULT% | findstr /i "qwen4" >nul && set "HD=256" || set "HD=64"
)
if not exist "%VAULT%\vault.bin" if not exist "%VAULT%\vault.cv8" (
  call :err "no vault at %VAULT%"
  exit /b 1
)
echo === %VAULT%  (head dim %HD%) ===
echo === %VAULT% head dim %HD% >> "%LOG%"
echo 0/1 keelcheck preflight ...
"target\release\examples\keelcheck.exe" "%VAULT%" 160 >> "%LOG%" 2>&1
if errorlevel 1 (
  call :err "keelcheck FAILED on %VAULT% - see %LOG%"
  exit /b 1
)
echo    keelcheck OK
echo 1/1 recall ladder: %CTXS% contexts x 6 facts per config, results in %KEEL_RESULTS%
%PY% tools\keel\recall_engine.py --cube target\release\cube.exe --vault "%VAULT%" --wikitext "%KEEL_WIKITEXT%" --contexts %CTXS% --specs %KEEL_SPECS% --head-dim %HD% --threads 14 --log "%KEEL_RESULTS%" %KEEL_EXTRA%
if errorlevel 1 (
  call :err "recall test failed on %VAULT% - see %LOG% and the _engine log next to %KEEL_RESULTS%"
  exit /b 1
)
exit /b 0

:err
echo %~1
echo ERROR: %~1 >> "%LOG%"
exit /b 0

:done
echo done >> "%LOG%"
echo.
echo DONE. Results are in %KEEL_RESULTS%
if not "%CUBE_NOPAUSE%"=="1" pause
endlocal & exit /b 0

:fail
echo FAILED >> "%LOG%"
if not "%CUBE_NOPAUSE%"=="1" pause
endlocal & exit /b 1
