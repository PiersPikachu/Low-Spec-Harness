@echo off
REM Phase 1 -- READ-ONLY cube inventory for the storage optimizer.
REM Scans Hermes + JEPA for data cubes, verifies decode paths, measures step sizes.
REM Writes phase1_report.json next to the script. Never modifies a cube.
setlocal
call "%~dp0find_py.bat"
"%PY%" "%~dp0phase1_inventory.py" %*
endlocal
pause
