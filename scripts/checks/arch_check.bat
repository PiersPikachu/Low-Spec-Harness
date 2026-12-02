@echo off
REM arch_check.bat [--quick] - every architecture the packer accepts, end to end, against Hugging Face transformers:
REM   synthetic checkpoints (Llama tied + F32 norms, Qwen2 biases, Qwen3, Qwen3-MoE, Qwen3-MoE with dense layers,
REM   gpt-oss MXFP4, gpt-oss with bf16 experts + tied embeddings) -> cube pack -> cube_vault compare (bit-identical)
REM   -> engine vs transformers float32 (logits relL2, same argmax, identical greedy tokens).
REM Engine runs: CPU defaults; MoE also a 1-slot RAM cache + prefetch and the host stand-in tier; every model --gpu.
REM --quick: CPU defaults only. Needs torch + transformers (installed with pip if missing). Run build.bat first.
REM Log: data\logs\arch_check_log.txt
setlocal EnableDelayedExpansion
cd /d "%~dp0..\.."
set "ROOT=%CD%\"
if not exist data\logs mkdir data\logs
set "LOG=%ROOT%data\logs\arch_check_log.txt"
if not defined PY set "PY=py -3"
set "CUBE=%ROOT%target\release\cube.exe"
> "%LOG%" echo arch_check %date% %time%
if not exist "%CUBE%" (echo %CUBE% missing: run build.bat first & >> "%LOG%" echo no cube.exe & goto :done)
echo [%time%] 1/2 torch + transformers
%PY% -c "import torch, transformers" >nul 2>&1
if !errorlevel! neq 0 (
  echo     installing torch ^(CPU^) + transformers with pip...
  %PY% -m pip install --quiet --disable-pip-version-check torch --index-url https://download.pytorch.org/whl/cpu >> "%LOG%" 2>&1
  %PY% -m pip install --quiet --disable-pip-version-check transformers >> "%LOG%" 2>&1
)
%PY% -c "import torch, transformers; print('torch', torch.__version__, 'transformers', transformers.__version__)" >> "%LOG%" 2>&1
echo [%time%] 2/2 pack + compare + engine vs transformers (one line per step)
%PY% "%ROOT%tools\arch_check.py" --cube "%CUBE%" %1 >> "%LOG%" 2>&1
:done
echo.
findstr /b /c:"PASS" /c:"FAIL" /c:"SKIP" /c:"ARCH CHECK" /c:"torch" /c:"Traceback" "%LOG%"
echo full log: %LOG%
endlocal
if not defined CUBE_NOPAUSE pause
