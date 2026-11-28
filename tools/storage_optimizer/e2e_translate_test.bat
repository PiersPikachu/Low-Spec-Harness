@echo off
REM End-to-end translator test on COPIES (your real cubes are never touched).
REM Round trips, each checked by sha256 against the original files:
REM   A: S1 apply -> revert           B: S4 apply -> revert
REM   C: S1 apply -> S4 apply (composed via ccs_v1) -> revert
REM Also runs the real Hermes CubeContextStore on every S1 file (decompress_all must be lossless).
setlocal
cd /d "%~dp0"
if not defined PY set "PY=C:\Users\1fred\Desktop\AI\JEPA\Cubellm\venv\Scripts\python.exe"
set "E2E=%~dp0_e2e"
set "LOG=%~dp0e2e_translate_log.txt"
if exist "%E2E%" rmdir /s /q "%E2E%"
mkdir "%E2E%\cubes"
echo [%time%] rebuilding the ORIGINAL cubes (pre-step) into %E2E%\cubes
"%PY%" make_fixture.py "%E2E%\cubes"
if errorlevel 1 (echo FIXTURE FAILED & >> "%LOG%" echo ROUND TRIP FAIL: fixture could not be built & goto :eof)
REM state for this test only AFTER the fixture is built from the real manifest
set "CUBE_TRANSLATE_STATE=%E2E%\state"
set "CUBE_OPT_STATE=%E2E%\state"
"%PY%" -c "import hashlib,glob,json;json.dump({p:hashlib.sha256(open(p,'rb').read()).hexdigest() for p in glob.glob(r'%E2E%\cubes\*.skill')},open(r'%E2E%\orig.json','w'))"
> "%LOG%" echo e2e translate test %date% %time%

call :step A_s1_apply  --to ccs_v1_min --apply
call :hermes A
call :step A_revert    --to ccs_v1 --apply
call :check A
call :step B_s4_apply  --to text_compact_v3 --compat cte --apply
call :step B_revert    --to ccs_v1 --apply
call :check B
call :step C_s1_apply  --to ccs_v1_min --apply
call :hermes C
call :step C_s4_apply  --to text_compact_v3 --compat cte --apply
call :step C_revert    --to ccs_v1 --apply
call :check C
echo [%time%] done. log: %LOG%
type "%LOG%"
endlocal
if not defined CUBE_NOPAUSE pause
exit /b

:step
echo [%time%] %1
set "NAME=%1"
shift
"%PY%" cube_translate.py "%E2E%\cubes" %1 %2 %3 %4 %5 > "%E2E%\%NAME%.txt" 2>&1
>> "%LOG%" echo --- %NAME%
findstr /b /c:"status:" /c:"bytes" /c:"REFUSED" /c:"Traceback" "%E2E%\%NAME%.txt" >> "%LOG%"
exit /b

:check
"%PY%" -c "import hashlib,json;o=json.load(open(r'%E2E%\orig.json'));bad=[p for p,h in o.items() if hashlib.sha256(open(p,'rb').read()).hexdigest()!=h];print('ROUND TRIP %1: %%d/%%d files byte-identical to the originals'%%(len(o)-len(bad),len(o))+('' if o else '  FAIL: no files tested'));[print('  DIFF',p) for p in bad]" >> "%LOG%"
exit /b

:hermes
"%PY%" e2e_hermes_check.py "%E2E%\cubes" %1 >> "%LOG%" 2>&1
exit /b
