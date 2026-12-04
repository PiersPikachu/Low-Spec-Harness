@echo off
REM All storage-optimizer regression suites. Read-only on your cubes: every suite works on temp copies
REM rebuilt from the ORIGINALS (manifest backups), so results do not depend on the live folder's step.
REM   1. hermes_patch\test_hermes_patch.py  installed Hermes vs original module (T1-T9); other writers' files
REM                                         refused by its gate unless it has layout support
REM   2. test_rebundle.py                   ingestion -> rebundle -> revert (installed Hermes)
REM   3. e2e_translate_test.bat             S1 / S4 / S1->S4 round trips, byte-exact
REM   4. test_variants.py                   files from other cube writers (padded layers): recover, exact inverse,
REM                                         the STAGED reader reads them, S4 gates, S5 bundle gates
REM   5. test_folders.py                   bundle_folders.py: merge, move, delete, cube text as harness skills;
REM                                         compress_into.py (the Skill compressor tab);
REM                                         refusals, audit after each (own temp state; installed Hermes)
REM   + manifest guard: the real translate_manifest.jsonl must be byte-identical before and after
REM Log: storage_optimizer\run_tests_log.txt
setlocal
cd /d "%~dp0"
call "%~dp0find_py.bat"
set "LOG=%~dp0run_tests_log.txt"
set "CUBE_NOPAUSE=1"
> "%LOG%" echo storage optimizer tests %date% %time%
set "GUARD=%TEMP%\cube_opt_manifest_guard.json"
"%PY%" manifest_guard.py save "%GUARD%"
echo [%time%] 1/5 Hermes patch suite
>> "%LOG%" echo === test_hermes_patch
"%PY%" hermes_patch\test_hermes_patch.py --installed >> "%LOG%" 2>&1
echo [%time%] 2/5 rebundle suite
>> "%LOG%" echo === test_rebundle
"%PY%" test_rebundle.py >> "%LOG%" 2>&1
echo [%time%] 3/5 translate round trips
>> "%LOG%" echo === e2e_translate_test
"%PY%" -c "import optimizer_env as e,os,sys;sys.exit(0 if os.path.exists(os.path.join(e.STATE,'translate_manifest.jsonl')) else 1)"
if errorlevel 1 (
  >> "%LOG%" echo RESULT SKIP: no change log in the state folder yet ^(the round trips rebuild the originals from it^)
) else (
  call e2e_translate_test.bat > nul
  type e2e_translate_log.txt >> "%LOG%"
  if exist _e2e rmdir /s /q _e2e
)
echo [%time%] 4/5 other writers' files
>> "%LOG%" echo === test_variants
REM the staged reader (hermes_patch\staging) is the one these files need; suites 1-3 test the installed one
set "CUBE_OPT_HERMES_CCS_DIR=%~dp0hermes_patch\staging"
"%PY%" test_variants.py >> "%LOG%" 2>&1
set "CUBE_OPT_HERMES_CCS_DIR="
echo [%time%] 5/5 folder moves, merges, deletes, harness skills
>> "%LOG%" echo === test_folders
"%PY%" test_folders.py >> "%LOG%" 2>&1
>> "%LOG%" echo === manifest guard
"%PY%" manifest_guard.py check "%GUARD%" >> "%LOG%" 2>&1
echo [%time%] done
findstr /c:"RESULT" /c:"ROUND TRIP" /c:"HERMES " /c:"FAIL" /c:"Traceback" "%LOG%"
echo full log: %LOG%
endlocal
if not defined CUBE_NOPAUSE pause
