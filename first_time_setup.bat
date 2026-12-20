@echo off
REM first_time_setup.bat - run once after downloading (git clone / zip) or after moving or copying this folder.
REM Makes Cube Harness fit the folder it is sitting in; writes only inside this folder:
REM   1. checks the tools: Rust (cargo) to build; optional: Python 3.10+ (plugins, MCP-enabled artifacts, Optimizer,
REM      Skill compressor), the NVIDIA driver and the CUDA 12 toolkit's NVRTC (the GPU; without them the CPU runs models)
REM   2. builds cube-harness.exe and cube.exe (build.bat) if they are not built yet, or were built from another commit
REM      (after a git pull: run this again, or build.bat)
REM   3. "cube setup": creates data\ (vaults, skills, logs, skill_cubes, optimizer, ...); if this folder was moved or
REM      copied, every setting that pointed inside the old folder now points inside this one, settings that point at
REM      folders or files that do not exist here go back to their defaults; finds a Python for the optimizer
REM   4. tells you how to start: run.bat
REM Models, skills, artifacts and your own folders are not part of the download: get models in the Models tab.
REM Log: data\logs\first_time_setup_log.txt
setlocal EnableDelayedExpansion
cd /d "%~dp0"
set "ROOT=%CD%\"
if not exist data\logs mkdir data\logs
set "LOG=%ROOT%data\logs\first_time_setup_log.txt"
> "%LOG%" echo first_time_setup %date% %time%  folder: %ROOT%
echo.
echo Cube Harness - first-time setup for %ROOT%
echo.
echo [!time!] 1/4 checking tools
where cargo >nul 2>nul
if errorlevel 1 (
  set "NOCARGO=1"
  echo   Rust: NOT FOUND - install it from https://rustup.rs ^(and the "Desktop development with C++" tools it asks for^), then run this again
  >> "%LOG%" echo Rust: not found
) else (
  for /f "delims=" %%v in ('cargo --version') do echo   Rust: %%v& >> "%LOG%" echo Rust: %%v
)
call "%ROOT%tools\storage_optimizer\find_py.bat"
if defined PY (
  for /f "delims=" %%v in ('"%PY%" --version 2^>^&1') do echo   Python: %%v ^(%PY%^)& >> "%LOG%" echo Python: %%v %PY%
) else (
  echo   Python: not found - optional: plugins ^(the web tool, ones the model writes^), MCP-enabled artifacts and the
  echo           Optimizer and Skill compressor tabs need Python 3.10+ from https://python.org
  >> "%LOG%" echo Python: not found
)
set "GPUDRV="
where nvidia-smi >nul 2>nul && set "GPUDRV=1"
if defined GPUDRV (
  echo   NVIDIA GPU driver: found
  >> "%LOG%" echo GPU driver: found
) else (
  echo   NVIDIA GPU driver: not found - models run on the CPU
  >> "%LOG%" echo GPU driver: not found
)
rem NVRTC compiles the GPU kernels when the harness first uses the GPU (CUDA 12: nvrtc64_120_0.dll, on PATH)
set "NVRTC="
for /f "delims=" %%d in ('where nvrtc64_12*.dll 2^>nul') do if not defined NVRTC set "NVRTC=%%d"
set "NVRTC_OTHER="
if not defined NVRTC for /f "delims=" %%d in ('where nvrtc64_*.dll 2^>nul') do if not defined NVRTC_OTHER set "NVRTC_OTHER=%%d"
if defined NVRTC (
  echo   NVRTC ^(CUDA 12 toolkit^): !NVRTC!
  >> "%LOG%" echo NVRTC: !NVRTC!
) else if defined NVRTC_OTHER (
  echo   NVRTC: found !NVRTC_OTHER!, but the harness is built for CUDA 12 ^(nvrtc64_120_0.dll^) - install the CUDA 12
  echo          toolkit, or models run on the CPU
  >> "%LOG%" echo NVRTC: other version !NVRTC_OTHER!
) else if defined GPUDRV (
  echo   NVRTC ^(CUDA 12 toolkit^): not found on PATH - the GPU is not used and models run on the CPU until you install
  echo          the CUDA 12 toolkit from https://developer.nvidia.com/cuda-downloads ^(it puts nvrtc on PATH^)
  >> "%LOG%" echo NVRTC: not found
) else (
  >> "%LOG%" echo NVRTC: not found ^(no GPU driver either^)
)

echo [!time!] 2/4 build
rem build when the programs are missing, or were built from another commit than this one (git pull, checkout)
set "REV="
for /f %%r in ('git rev-parse HEAD 2^>nul') do set "REV=%%r"
set "BUILT="
if exist "data\build_rev.txt" set /p BUILT=<"data\build_rev.txt"
set "NEED="
if not exist "target\release\cube.exe" set "NEED=programs not built yet"
if not exist "target\release\cube-harness.exe" set "NEED=programs not built yet"
if not defined NEED if defined REV if not "!REV!"=="!BUILT!" set "NEED=the source changed since the last build"
if not defined NEED (
  echo   already built from this version ^(build.bat rebuilds after your own edits^)
  >> "%LOG%" echo build: up to date !REV!
  goto :setup
)
echo   !NEED!
>> "%LOG%" echo build needed: !NEED! ^(built "!BUILT!", now "!REV!"^)
if defined NOCARGO (
  echo   cannot build without Rust - install it, then run this file again
  >> "%LOG%" echo build: skipped, no Rust
  goto :done
)
echo   building - the first build takes several minutes, later ones less ...
rem build.bat must not pause here; a caller's own CUBE_NOPAUSE is put back afterwards
set "FTS_NOPAUSE=%CUBE_NOPAUSE%"
set "CUBE_NOPAUSE=1"
call build.bat
set "CUBE_NOPAUSE=%FTS_NOPAUSE%"
if not exist "target\release\cube.exe" (
  echo   BUILD FAILED - see data\logs\build_log.txt
  >> "%LOG%" echo build: FAILED
  goto :done
)
>> "%LOG%" echo build: OK

:setup
echo [!time!] 3/4 settings for this folder
"target\release\cube.exe" setup > "%TEMP%\cube_setup_out.txt" 2>&1
set "RC=!errorlevel!"
type "%TEMP%\cube_setup_out.txt"
type "%TEMP%\cube_setup_out.txt" >> "%LOG%"
del "%TEMP%\cube_setup_out.txt" >nul 2>nul
if not "!RC!"=="0" (
  echo   SETUP FAILED ^(exit !RC!^)
  >> "%LOG%" echo setup: FAILED exit !RC!
  goto :done
)

echo [!time!] 4/4 done
echo.
echo   Start Cube Harness with run.bat. Then: Models tab - find a model and install it (it is converted into a
echo   lossless vault in data\vaults); Messages tab - chat. Moved this folder later? Run this file again
echo   (the window also does it by itself when it starts in a new place).
>> "%LOG%" echo done

:done
echo.
echo Log: %LOG%
if not defined CUBE_NOPAUSE pause
