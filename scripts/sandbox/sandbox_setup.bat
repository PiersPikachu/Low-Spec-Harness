@echo off
rem sandbox_setup.bat - the WSL sandbox "cube-sandbox" for running artifact code cut off from Windows.
rem   Installs Ubuntu 24.04 into WSL under that name (about 2.5 GB on C: with the toolchains), installs Python, C/C++,
rem   Node.js, Go, Java, Rust and Graphviz in it, and isolates it: no Windows drives mounted, no starting Windows programs,
rem   code runs as an unprivileged user. Then checks the isolation. Re-run to update. Writes data\logs\sandbox_setup_log.txt.
rem   Use it: Artifacts tab > "in the sandbox", or Config > "Run artifact code in the WSL sandbox".
rem   Remove it: wsl --unregister cube-sandbox
setlocal EnableDelayedExpansion
rem wsl.exe reports errors as negative exit codes: every check is '!errorlevel! neq 0'
cd /d "%~dp0..\.."
set "ROOT=%CD%\"
if not exist data\logs mkdir data\logs
set "LOG=%ROOT%data\logs\sandbox_setup_log.txt"
echo sandbox setup %DATE% %TIME% > "%LOG%"
where wsl >nul 2>&1
if !errorlevel! neq 0 (echo WSL is not available on this PC >> "%LOG%" & goto :done)
wsl -d cube-sandbox -u root --exec true <nul >nul 2>&1
if !errorlevel! neq 0 (
  echo Installing Ubuntu 24.04 into WSL as "cube-sandbox" ^(download, a few minutes^) ...
  echo ===== wsl --install Ubuntu-24.04 --name cube-sandbox --no-launch >> "%LOG%"
  wsl --install Ubuntu-24.04 --name cube-sandbox --no-launch <nul >> "%LOG%" 2>&1
  if !errorlevel! neq 0 (echo WSL install failed - see above >> "%LOG%" & goto :done)
  wsl -d cube-sandbox -u root --exec true <nul >> "%LOG%" 2>&1
  if !errorlevel! neq 0 (echo the new cube-sandbox distro does not start - see above >> "%LOG%" & goto :done)
)
echo Installing the toolchains inside it ^(several minutes^) ...
echo ===== setup.sh >> "%LOG%"
rem the script goes in through stdin: works also once Windows drives are no longer mounted in there
wsl -d cube-sandbox -u root --exec bash -c "tr -d '\r' > /tmp/sandbox_setup.sh && bash /tmp/sandbox_setup.sh" < "scripts\sandbox\setup.sh" >> "%LOG%" 2>&1
if !errorlevel! neq 0 (echo sandbox setup failed - see above >> "%LOG%" & goto :done)
echo Restarting it with the isolation settings and checking them ...
wsl --terminate cube-sandbox >> "%LOG%" 2>&1
rem start it once and give its boot command a moment
wsl -d cube-sandbox -u runner --exec sleep 3 <nul >nul 2>&1
echo ===== isolation check >> "%LOG%"
rem leaks: a Windows drive or share mounted (drvfs / 9p), the .exe handler still registered, cmd.exe on PATH
set "LEAK="
rem (no double quotes inside the sh -c text: cmd would end its quoting there and read the | and && itself)
for /f "usebackq delims=" %%L in (`wsl -d cube-sandbox -u runner --exec sh -c "grep -E ' (drvfs|9p) ' /proc/mounts | cut -d' ' -f2 | sed 's/^/mounted: /'; [ -e /proc/sys/fs/binfmt_misc/WSLInterop ] && echo 'Windows .exe handler still registered'; command -v cmd.exe powershell.exe 2>/dev/null; true" ^<nul`) do (
  echo LEAK: %%L >> "%LOG%"
  set "LEAK=1"
)
wsl -d cube-sandbox -u runner --exec sh -c "echo user: $(id -un); echo Windows drives or shares mounted: $(grep -cE ' (drvfs|9p) ' /proc/mounts); python3 --version" <nul >> "%LOG%" 2>&1
if defined LEAK (echo NOT ISOLATED - Windows drives or programs are still reachable from the sandbox, see above >> "%LOG%" & goto :done)
echo SANDBOX READY - isolated: no Windows drives, no Windows programs, user runner >> "%LOG%"
:done
type "%LOG%"
echo.
echo Log saved to %LOG%
if not defined CUBE_NOPAUSE pause
