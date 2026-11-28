@echo off
REM All storage-optimizer regression suites. Read-only on your cubes: every suite works on temp copies
REM rebuilt from the ORIGINALS (manifest backups), so results do not depend on the live folder's step.
REM   1. hermes_patch\test_hermes_patch.py  installed Hermes vs original module (T1-T9)
REM   2. test_rebundle.py                   ingestion -> rebundle -> revert (installed Hermes)
REM   3. e2e_translate_test.bat             S1 / S4 / S1->S4 round trips, byte-exact
REM   + manifest guard: the real translate_manifest.jsonl must be byte-identical before and after
REM Log: storage_optimizer\run_tests_log.txt
setlocal
cd /d "%~dp0"
if not defined PY set "PY=C:\Users\1fred\Desktop\AI\JEPA\Cubellm\venv\Scripts\python.exe"
set "LOG=%~dp0run_tests_log.txt"
set "CUBE_NOPAUSE=1"
> "%LOG%" echo storage optimizer tests %date% %time%
set "GUARD=%TEMP%\cube_opt_manifest_guard.json"
"%PY%" manifest_guard.py save "%GUARD%"
echo [%time%] 1/3 Hermes patch suite
>> "%LOG%" echo === test_hermes_patch
"%PY%" hermes_patch\test_hermes_patch.py --installed >> "%LOG%" 2>&1
echo [%time%] 2/3 rebundle suite
>> "%LOG%" echo === test_rebundle
"%PY%" test_rebundle.py >> "%LOG%" 2>&1
echo [%time%] 3/3 translate round trips
>> "%LOG%" echo === e2e_translate_test
call e2e_translate_test.bat > nul
type e2e_translate_log.txt >> "%LOG%"
if exist _e2e rmdir /s /q _e2e
>> "%LOG%" echo === manifest guard
"%PY%" manifest_guard.py check "%GUARD%" >> "%LOG%" 2>&1
echo [%time%] done
findstr /c:"RESULT" /c:"ROUND TRIP" /c:"HERMES " /c:"FAIL" /c:"Traceback" "%LOG%"
echo full log: %LOG%
endlocal
if not defined CUBE_NOPAUSE pause
