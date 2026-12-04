@echo off
REM cube_plan.bat - the storage optimizer's memory plan ("model cube") for the lossless 14B: the Models-tab tuner tries
REM each draft that fits with layers held in VRAM (gpu_hold auto; the largest draft also at draft depth k=12), then the
REM largest draft with none held (baseline). A mixture-of-experts vault as %1 (e.g. data\vaults\vault_gpt-oss-20b_mxf2):
REM output layer on the GPU vs the CPU and the expert prefetch depth, against no VRAM tiers (mode cpu).
REM Every candidate must give the same greedy text; the fastest goes to the vault's tuned.json, which the app applies
REM when you select the model ('Use in chat'). Weights are not touched. An existing tuned.json is copied to
REM data\optimizer\backup first. Close the app and other GPU programs. Time: ~30 min. Log: data\logs\cube_plan_log.txt
setlocal EnableDelayedExpansion
cd /d "%~dp0..\.."
set "ROOT=%CD%\"
if not exist data\logs mkdir data\logs
set "LOG=%ROOT%data\logs\cube_plan_log.txt"
set "CUBE=%ROOT%target\release\cube.exe"
set "T=%ROOT%data\vaults\vault_hermes14b_huff"
if not "%~1"=="" set "T=%~f1"
> "%LOG%" echo cube_plan %date% %time%  vault: %T%
if not exist "%CUBE%" (echo %CUBE% missing: run build.bat first & >> "%LOG%" echo no cube.exe & goto :done)
if exist "%T%\tuned.json" (
  if not exist data\optimizer\backup mkdir data\optimizer\backup
  set "STAMP=%date:~-4%%date:~3,2%%date:~0,2%_%time:~0,2%%time:~3,2%"
  set "STAMP=!STAMP: =0!"
  copy /y "%T%\tuned.json" "data\optimizer\backup\tuned_!STAMP!.json" >nul
  echo [!time!] previous tuned.json saved to data\optimizer\backup\tuned_!STAMP!.json
  >> "%LOG%" echo previous tuned.json saved to data\optimizer\backup\tuned_!STAMP!.json
)
echo [!time!] planning (each candidate twice; progress lines follow)
"%CUBE%" tune "%T%" >> "%LOG%" 2>&1
echo [!time!] done
>> "%LOG%" echo === tuned.json
if exist "%T%\tuned.json" type "%T%\tuned.json" | findstr /C:"\"date\"" /C:"\"tok_s\"" /C:"\"draft\"" /C:"\"gpu_hold\"" /C:"\"k\"" /C:"\"cpu_head\"" /C:"\"moe_prefetch\"" /C:"\"mode\"" /C:"\"how\"" /C:"baseline" /C:"gain_pct" /C:"\"error\"" >> "%LOG%"
findstr /C:"memory plan" /C:"configuration(s)" /C:"run 1:" /C:"run 2:" /C:"mean" /C:"noise" /C:"best:" /C:"plan:" /C:"rejected" /C:"rror" "%LOG%"
:done
echo Log: %LOG%
if not defined CUBE_NOPAUSE pause
