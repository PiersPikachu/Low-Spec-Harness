@echo off
REM Phase 4b -- S5: one lzma bundle per folder + a small stub at every cube path (paths stay valid).
REM   bundle.bat                 dry run on the Hermes cubes folder: build + every gate, nothing written
REM   bundle.bat apply           write _bundle.cvb + stubs (backup, atomic, manifest)
REM   bundle.bat revert          stubs -> exact original v1 files; bundle moved to backup
REM   bundle.bat apply "D:\x"    any other folder
REM Needs the Phase 4b Hermes patch installed (hermes_patch\install_hermes_patch.bat); apply refuses otherwise.
REM After revert, migrate.bat apply brings the files back to S1.
setlocal
cd /d "%~dp0"
if not defined PY set "PY=C:\Users\1fred\Desktop\AI\JEPA\Cubellm\venv\Scripts\python.exe"
set "DIR=C:\Users\1fred\Desktop\AI\Hermes\cube_knowledge_base\cubes"
if not "%~2"=="" set "DIR=%~2"
set "LOG=%~dp0bundle_log.txt"
set "MODE=%~1"
if "%MODE%"=="" set "MODE=dry"
echo [%time%] bundle mode=%MODE% folder=%DIR%
if /i "%MODE%"=="dry"    "%PY%" cube_bundle.py "%DIR%" > "%LOG%" 2>&1
if /i "%MODE%"=="apply"  "%PY%" cube_bundle.py "%DIR%" --apply > "%LOG%" 2>&1
if /i "%MODE%"=="revert" "%PY%" cube_bundle.py "%DIR%" --revert > "%LOG%" 2>&1
echo [%time%] finished
if /i "%MODE%"=="apply" (
  echo [%time%] auditing every migrated cube
  "%PY%" verify_applied.py >> "%LOG%" 2>&1
)
type "%LOG%"
endlocal
if not defined CUBE_NOPAUSE pause
