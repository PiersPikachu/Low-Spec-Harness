@echo off
rem kv_bench.bat [VAULT [CONTEXTS]] - the KV device (decode attention on the GPU over KEEL's packed codes) vs the CPU
rem   --kv16 path. VAULT defaults to data\vaults\vault_gpt-oss-20b_mxf2, CONTEXTS to 2048,8192,32768.
rem     1/4 build cube.exe, kvcheck (cube-gpu) and kvdevcheck (cube-engine)
rem     2/4 kvcheck: the kernels on this GPU at gpt-oss's attention shape vs an f64 reference, then their speed (~1 min)
rem     3/4 kvdevcheck: the engine's mirror of its KV (rows, KEEL codes, means, rewind) through a host stand-in, on
rem         data\test_vaults\tiny_qmoe_huff and data\vaults\vault_qwen3-0_6b_huff when present (a few minutes)
rem     4/4 tools\keel\kvbench.py: decode tok/s per mode at each context on VAULT (prompt grown 2K -> 8K -> 32K)
rem   Env: KV_RESULTS (default ..\..\Compression\kvbench_results.txt, else data\logs\kvbench_results.txt)
rem        KEEL_WIKITEXT (default ..\..\Compression\models\wikitext2_test.parquet), KV_EXTRA (extra kvbench.py arguments)
rem   Log: data\logs\kv_bench_log.txt. CUBE_NOPAUSE=1 skips the final pause.
setlocal
cd /d "%~dp0..\.."
set "ROOT=%CD%\"
if not exist data\logs mkdir data\logs
set "LOG=%ROOT%data\logs\kv_bench_log.txt"
set "VAULT=%~1"
if "%VAULT%"=="" set "VAULT=%ROOT%data\vaults\vault_gpt-oss-20b_mxf2"
set "CTXS=%~2"
if "%CTXS%"=="" set "CTXS=2048,8192,32768"
if "%KV_RESULTS%"=="" if exist "%ROOT%..\..\Compression" set "KV_RESULTS=%ROOT%..\..\Compression\kvbench_results.txt"
if "%KV_RESULTS%"=="" set "KV_RESULTS=%ROOT%data\logs\kvbench_results.txt"
if "%KEEL_WIKITEXT%"=="" set "KEEL_WIKITEXT=%ROOT%..\..\Compression\models\wikitext2_test.parquet"
set "PY=python"
where py >nul 2>nul
if not errorlevel 1 set "PY=py -3"
echo kv_bench [%*] vault=%VAULT% contexts=%CTXS%  (%DATE% %TIME%) >> "%LOG%"
if not exist "%VAULT%\vault.bin" if not exist "%VAULT%\vault.cv8" (
  call :err "no vault at %VAULT%"
  goto :fail
)
if not exist "%KEEL_WIKITEXT%" (
  call :err "no WikiText parquet at %KEEL_WIKITEXT% - set KEEL_WIKITEXT"
  goto :fail
)
echo 1/4 building cube.exe, kvcheck and kvdevcheck (quick when nothing changed) ...
cargo build --release -p cube-cli >> "%LOG%" 2>&1
if errorlevel 1 (
  call :err "build of cube-cli failed - see %LOG%"
  goto :fail
)
cargo build --release -p cube-gpu --example kvcheck >> "%LOG%" 2>&1
if errorlevel 1 (
  call :err "build of kvcheck failed - see %LOG%"
  goto :fail
)
cargo build --release -p cube-engine --example kvdevcheck >> "%LOG%" 2>&1
if errorlevel 1 (
  call :err "build of kvdevcheck failed - see %LOG%"
  goto :fail
)
echo. >> "%KV_RESULTS%"
echo === %DATE% %TIME% kvcheck (GPU kernels, gpt-oss attention shape, no model) === >> "%KV_RESULTS%"
echo 2/4 kvcheck: kernels vs reference, then speed ...
"target\release\examples\kvcheck.exe" "%CTXS%" > "%ROOT%data\logs\kvcheck_out.txt" 2>&1
set "KC=%ERRORLEVEL%"
type "%ROOT%data\logs\kvcheck_out.txt"
type "%ROOT%data\logs\kvcheck_out.txt" >> "%KV_RESULTS%"
type "%ROOT%data\logs\kvcheck_out.txt" >> "%LOG%"
if not "%KC%"=="0" (
  call :err "kvcheck FAILED - the GPU kernels disagree with the reference (see above)"
  goto :fail
)
echo 3/4 kvdevcheck: the engine's KV mirror ...
for %%V in ("%ROOT%data\test_vaults\tiny_qmoe_huff" "%ROOT%data\vaults\vault_qwen3-0_6b_huff") do (
  if exist "%%~V\vault.bin" (
    "target\release\examples\kvdevcheck.exe" "%%~V" 300 0 > "%ROOT%data\logs\kvdevcheck_out.txt" 2>&1
    if errorlevel 1 (
      type "%ROOT%data\logs\kvdevcheck_out.txt"
      type "%ROOT%data\logs\kvdevcheck_out.txt" >> "%LOG%"
      call :err "kvdevcheck FAILED on %%~V"
      goto :fail
    )
    type "%ROOT%data\logs\kvdevcheck_out.txt" >> "%LOG%"
    type "%ROOT%data\logs\kvdevcheck_out.txt" >> "%KV_RESULTS%"
    echo    kvdevcheck OK on %%~nxV
  )
)
%PY% -c "import numpy, pyarrow, tokenizers" 2>nul
if errorlevel 1 (
  echo installing numpy, pyarrow, tokenizers for %PY% ...
  %PY% -m pip install numpy pyarrow tokenizers >> "%LOG%" 2>&1
)
echo 4/4 decode speed on %VAULT% - prompt grown to each context, every mode decodes the same tokens ...
%PY% tools\keel\kvbench.py --cube target\release\cube.exe --vault "%VAULT%" --wikitext "%KEEL_WIKITEXT%" --contexts "%CTXS%" --threads 14 --log "%KV_RESULTS%" %KV_EXTRA%
if errorlevel 1 (
  call :err "kvbench failed - see %LOG% and the _engine log next to %KV_RESULTS%"
  goto :fail
)
echo done >> "%LOG%"
echo.
echo DONE. Results are in %KV_RESULTS%
if not "%CUBE_NOPAUSE%"=="1" pause
endlocal & exit /b 0

:err
echo %~1
echo ERROR: %~1 >> "%LOG%"
exit /b 0

:fail
echo FAILED >> "%LOG%"
if not "%CUBE_NOPAUSE%"=="1" pause
endlocal & exit /b 1
