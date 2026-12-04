@echo off
REM Phase 2 -- storage optimizer: plan the next dimensional step for every cube (READ-ONLY).
REM   storage_optimizer.bat                      default: --compat cte --min-gain 0.10
REM   storage_optimizer.bat --compat hermes      only steps Hermes CubeContextStore can still read
REM   storage_optimizer.bat --compat any         also steps needing the new ccs_v2 reader
REM Writes optimizer_plan.json next to this script. Never modifies a cube.
setlocal
call "%~dp0find_py.bat"
"%PY%" "%~dp0storage_optimizer.py" %*
endlocal
pause
