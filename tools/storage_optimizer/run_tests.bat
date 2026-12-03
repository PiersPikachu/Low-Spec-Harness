@echo off
REM All storage-optimizer regression suites. Read-only on your cubes: every suite works on temp copies
REM rebuilt from the ORIGINALS (manifest backups), so results do not depend on the live folder's step.
REM   1. hermes_patch\test_hermes_patch.py  installed Hermes vs original module (T1-T9)
REM   2. test_rebundle.py                   ingestion -> rebundle -> revert (installed Hermes)
REM   3. e2e_translate_test.bat             S1 / S4 / S1->S4 round trips, byte-exact
REM   4. test_variants.py                   files from other cube writers (padded layers): recover, exact inverse,
REM                                         Hermes reads them, S4 gates, S5 bundle gates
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
echo [%time%] 1/4 Hermes patch suite
>> "%LOG%" echo === test_hermes_patch
"%PY%" hermes_patch\test_hermes_patch.py --installed >> "%LOG%" 2>&1
echo [%time%] 2/4 rebundle suite
>> "%LOG%" echo === test_rebundle
"%PY%" test_rebundle.py >> "%LOG%" 2>&1
echo [%time%] 3/4 translate round trips
>> "%LOG%" echo === e2e_translate_test
call e2e_translate_test.bat > nul
type e2e_translate_log.txt >> "%LOG%"
if exist _e2e rmdir /s /q _e2e
echo [%time%] 4/4 other writers' files
>> "%LOG%" echo === test_variants
"%PY%" test_variants.py >> "%LOG%" 2>&1
>> "%LOG%" echo === manifest guard
"%PY%" manifest_guard.py check "%GUARD%" >> "%LOG%" 2>&1
echo [%time%] done
findstr /c:"RESULT" /c:"ROUND TRIP" /c:"HERMES " /c:"FAIL" /c:"Traceback" "%LOG%"
echo full log: %LOG%
endlocal
if not defined CUBE_NOPAUSE pause
