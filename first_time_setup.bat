@echo off
REM first_time_setup.bat - run once after downloading (git clone / zip) or after moving or copying this folder.
REM Makes Cube Harness fit the folder it is sitting in; writes only inside this folder:
REM   1. checks the tools: Rust (cargo) to build, Python 3.10+ for the storage optimizer / Skill compressor (optional)
REM   2. builds cube-harness.exe and cube.exe (build.bat) if they are not built yet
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
  echo   Python: not found - optional: the Optimizer and Skill compressor tabs need Python 3.10+ from https://python.org
  >> "%LOG%" echo Python: not found
)
where nvidia-smi >nul 2>nul && (echo   NVIDIA GPU driver: found& >> "%LOG%" echo GPU driver: found) || (echo   NVIDIA GPU driver: not found - models run on the CPU& >> "%LOG%" echo GPU driver: not found)

echo [!time!] 2/4 build
if exist "target\release\cube.exe" if exist "target\release\cube-harness.exe" (
  echo   already built ^(build.bat rebuilds^)
  >> "%LOG%" echo build: already built
  goto :setup
)
if defined NOCARGO (
  echo   cannot build without Rust - install it, then run this file again
  >> "%LOG%" echo build: skipped, no Rust
  goto :done
)
echo   building - the first build takes several minutes ...
set "CUBE_NOPAUSE=1"
call build.bat
set "CUBE_NOPAUSE="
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
