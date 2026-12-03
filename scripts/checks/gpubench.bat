@echo off
REM gpubench.bat - the prompt kernels timed one by one on the 14B's largest matrix (layer 0), 512 tokens: the fused kernel,
REM the once-decoded variants (ms per call, GFLOP/s, bit-identical to the fused kernel or not), and the copy speed to
REM VRAM from pageable vs page-locked RAM. Then the same on a mid layer. Time: ~1 min.
REM Log: data\logs\gpubench_log.txt
setlocal EnableDelayedExpansion
cd /d "%~dp0..\.."
set "ROOT=%CD%\"
if not exist data\logs mkdir data\logs
set "LOG=%ROOT%data\logs\gpubench_log.txt"
set "CUBE=%ROOT%target\release\cube.exe"
set "T=%ROOT%data\vaults\vault_hermes14b_huff"
> "%LOG%" echo gpubench %date% %time%
if not exist "%CUBE%" (echo %CUBE% missing: run build.bat first & >> "%LOG%" echo no cube.exe & goto :done)
echo [!time!] gpubench 14B layer 0, 512 tokens
"%CUBE%" gpubench "%T%" --tokens 512 --layer 0 >> "%LOG%" 2>&1
echo [!time!] gpubench 14B layer 20, 128 tokens
"%CUBE%" gpubench "%T%" --tokens 128 --layer 20 >> "%LOG%" 2>&1
echo [!time!] done
type "%LOG%"
:done
echo Log: %LOG%
if not defined CUBE_NOPAUSE pause
