@echo off
REM mixed_moe_check.bat - J2a: Qwen3-MoE models with dense layers between the MoE layers (decoder_sparse_step > 1,
REM mlp_only_layers). Builds a synthetic 4-layer checkpoint (layers 0 and 2 dense), then:
REM   1. cube pack                          (must accept it: 2 dense + 2 MoE layers)
REM   2. cube_vault.py compare              every tensor bit-identical to the checkpoint
REM   3. cube verify-source                 the same check, in Rust
REM   4. hf_reference.py                    the engine vs Hugging Face transformers (float32): logits relL2 < 1e-3, same
REM                                         argmax, identical greedy tokens; RAM-cache, host-tier and GPU-tier runs
REM                                         (needs torch + transformers: installed with pip if missing)
REM Run build.bat first. Log: data\logs\mixed_moe_check_log.txt
setlocal EnableDelayedExpansion
cd /d "%~dp0..\.."
set "ROOT=%CD%\"
if not exist data\logs mkdir data\logs
set "LOG=%ROOT%data\logs\mixed_moe_check_log.txt"
if not defined PY set "PY=py -3"
set "CUBE=%ROOT%target\release\cube.exe"
set "W=%TEMP%\cube_mixed_moe_check"
set FAILS=0
> "%LOG%" echo mixed_moe_check %date% %time%
if not exist "%CUBE%" (echo %CUBE% missing: run build.bat first & >> "%LOG%" echo no cube.exe & goto :done)
if exist "%W%" rmdir /s /q "%W%"
echo [%time%] 1/4 fixture + cube pack
%PY% "%ROOT%tools\storage_optimizer\make_hf_fixture.py" "%W%\hf" >> "%LOG%" 2>&1
"%CUBE%" pack "%W%\hf\qwen3_moe_mixed" "%W%\vault" >> "%LOG%" 2>&1
if !errorlevel! neq 0 (echo     pack FAILED & set /a FAILS+=1 & goto :done)
echo [%time%] 2/4 compare (Python reader)
>> "%LOG%" echo === compare
%PY% "%ROOT%tools\storage_optimizer\cube_vault.py" compare "%W%\vault" "%W%\hf\qwen3_moe_mixed" >> "%LOG%" 2>&1
if !errorlevel! neq 0 set /a FAILS+=1
echo [%time%] 3/4 verify-source (Rust)
>> "%LOG%" echo === verify-source
"%CUBE%" verify-source "%W%\vault" "%W%\hf\qwen3_moe_mixed" >> "%LOG%" 2>&1
if !errorlevel! neq 0 set /a FAILS+=1
echo [%time%] 4/4 engine vs Hugging Face transformers
%PY% -c "import torch, transformers" >nul 2>&1
if !errorlevel! neq 0 (
  echo     installing torch ^(CPU^) + transformers with pip...
  %PY% -m pip install --quiet --disable-pip-version-check torch --index-url https://download.pytorch.org/whl/cpu >> "%LOG%" 2>&1
  %PY% -m pip install --quiet --disable-pip-version-check transformers >> "%LOG%" 2>&1
)
%PY% -c "import torch, transformers; print('torch', torch.__version__, 'transformers', transformers.__version__)" >> "%LOG%" 2>&1
if !errorlevel! neq 0 (echo     torch/transformers unavailable: reference step skipped & >> "%LOG%" echo REFERENCE SKIPPED & set /a FAILS+=1 & goto :done)
for %%A in ("" "--expert-mb 0.01 --prefetch 2" "--dev-experts-cpu 3 --expert-mb 0.01" "--gpu --expert-mb 0.01") do (
  echo     engine options [%%~A]
  >> "%LOG%" echo === hf_reference [%%~A]
  %PY% "%ROOT%tools\hf_reference.py" "%CUBE%" "%W%\vault" "%W%\hf\qwen3_moe_mixed" --prompts 3 --gen 10 --engine-args "%%~A" >> "%LOG%" 2>&1
  if !errorlevel! neq 0 set /a FAILS+=1
)
:done
>> "%LOG%" echo RESULT: !FAILS! failing step(s)
echo.
findstr /c:"mixed MoE" /c:"COMPARE " /c:"verify-source" /c:"=== hf_reference" /c:"relL2" /c:"greedy" /c:"HF REFERENCE" /c:"error" /c:"Traceback" /c:"RESULT" "%LOG%"
echo full log: %LOG%
endlocal
if not defined CUBE_NOPAUSE pause
