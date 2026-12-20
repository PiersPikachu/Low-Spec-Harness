@echo off
rem build.bat - build the Rust Cube Harness (cube-harness.exe = the window, cube.exe = command line) and run the unit
rem tests. Writes data\logs\build_log.txt; after BUILD OK, data\build_rev.txt holds the git commit it built
rem (first_time_setup.bat rebuilds when that differs from the current commit).
rem   The GPU kernels are compiled by NVRTC (CUDA 12 toolkit) when the harness first uses the GPU. Set CUBE_NVCC=1 to
rem   compile them here with nvcc instead (needs the Visual Studio C++ tools; turns off fast reload and the sm_80 kernels).
setlocal
cd /d "%~dp0"
if not exist data\logs mkdir data\logs
set "LOG=%~dp0data\logs\build_log.txt"
tasklist /fi "imagename eq cube-harness.exe" 2>nul | find /i "cube-harness.exe" >nul
if not errorlevel 1 (
  echo Cube Harness is still open - close every Cube Harness window first ^(Windows cannot replace a running .exe^).
  echo build not started > "%LOG%"
  goto :fail
)
if not defined CUBE_NVCC goto :novc
rem nvcc needs cl.exe: load the Visual Studio C++ tools (VS2019 Build Tools, else whatever vswhere finds)
set VC=C:\Program Files (x86)\Microsoft Visual Studio\2019\BuildTools\VC\Auxiliary\Build\vcvars64.bat
if not exist "%VC%" for /f "usebackq delims=" %%i in (`"%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath 2^>nul`) do set "VC=%%i\VC\Auxiliary\Build\vcvars64.bat"
if exist "%VC%" call "%VC%" >nul
:novc
echo build %DATE% %TIME% > "%LOG%"
if exist data\build_rev.txt del data\build_rev.txt
echo Building ...
cargo build --release >> "%LOG%" 2>&1 || goto :fail
echo Testing ...
cargo test --release -p cube-vault -p cube-engine -p cube-core >> "%LOG%" 2>&1 || goto :fail
for /f %%r in ('git rev-parse HEAD 2^>nul') do > "data\build_rev.txt" echo %%r
echo BUILD OK >> "%LOG%"
echo.
echo BUILD OK - start the window with run.bat  (log: %LOG%)
if not defined CUBE_NOPAUSE pause
exit /b 0
:fail
echo BUILD FAILED >> "%LOG%"
type "%LOG%"
echo.
echo BUILD FAILED - log: %LOG%
if not defined CUBE_NOPAUSE pause
exit /b 1
