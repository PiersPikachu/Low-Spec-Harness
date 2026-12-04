@echo off
REM Phase 4 -- install the patched Hermes cube_context_store.py, test it in place, auto-restore on failure.
REM   install_hermes_patch.bat            install + test (restores the original if any check fails)
REM   install_hermes_patch.bat uninstall  put the original back (sha256-checked)
REM Original kept at: storage_optimizer\backup\hermes_src\cube_context_store.py.orig
REM Log: storage_optimizer\hermes_patch\install_log.txt
setlocal
cd /d "%~dp0"
call "%~dp0..\find_py.bat"
REM the installed Hermes reader: HERMES_CCS_DIR, else Hermes\skills next to the harness folder (<Hermes>\cube-harness-rs)
set "LIVE_DIR=%HERMES_CCS_DIR%"
if "%LIVE_DIR%"=="" set "LIVE_DIR=%~dp0..\..\..\..\skills\cube-context-store\scripts"
if not exist "%LIVE_DIR%\cube_context_store.py" (echo no Hermes cube_context_store.py in %LIVE_DIR% - set HERMES_CCS_DIR to its folder & goto :end_nolog)
set "LIVE=%LIVE_DIR%\cube_context_store.py"
set "ORIG=%~dp0..\backup\hermes_src\cube_context_store.py.orig"
set "LOG=%~dp0install_log.txt"
set "ORIG_SHA=E56206D1C283D9EA3947581CEF49259C961D2E856D84ECBD239DAB785F1BC66C"
> "%LOG%" echo hermes patch %1 %date% %time%

if /i "%~1"=="uninstall" goto :uninstall

echo [%time%] checking the backup is the untouched original
"%PY%" -c "import hashlib,sys;sys.exit(0 if hashlib.sha256(open(r'%ORIG%','rb').read()).hexdigest().upper()=='%ORIG_SHA%' else 1)"
if errorlevel 1 (echo backup sha mismatch - aborting & >> "%LOG%" echo ABORT backup sha mismatch & goto :end)
echo [%time%] installing staged module
copy /y "%~dp0staging\cube_context_store.py" "%LIVE%" >nul
echo [%time%] running the test suite against the INSTALLED module
"%PY%" test_hermes_patch.py "%LIVE_DIR%" >> "%LOG%" 2>&1
if errorlevel 1 (
  echo [%time%] TESTS FAILED - restoring the original
  copy /y "%ORIG%" "%LIVE%" >nul
  >> "%LOG%" echo RESTORED original after failure
) else (
  echo [%time%] all checks pass - patch installed
  >> "%LOG%" echo INSTALLED
)
goto :end

:uninstall
echo [%time%] restoring the original module
copy /y "%ORIG%" "%LIVE%" >nul
"%PY%" -c "import hashlib;print('live sha matches original:',hashlib.sha256(open(r'%LIVE%','rb').read()).hexdigest().upper()=='%ORIG_SHA%')" >> "%LOG%"

:end
findstr /c:"RESULT" /c:"FAIL" /c:"INSTALLED" /c:"RESTORED" /c:"ABORT" /c:"live sha" "%LOG%"
echo full log: %LOG%
endlocal
:end_nolog
if not defined CUBE_NOPAUSE pause
