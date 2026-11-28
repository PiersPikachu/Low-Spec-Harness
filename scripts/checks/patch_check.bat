@echo off
rem patch_check.bat ^<dense vault folder^> - rank-1 weight patches: GPU engine vs CPU engine, both patched
rem   example: patch_check.bat D:\models\vault_qwen3_0_6b_huff
setlocal
cd /d "%~dp0..\.."
set "ROOT=%CD%\"
if not exist data\logs mkdir data\logs
if "%~1"=="" (echo usage: patch_check.bat ^<vault folder^> & exit /b 2)
target\release\cube.exe patch-test-file "%~1" data\logs\patch_test.wpat > data\logs\patch_check_log.txt 2>&1
if errorlevel 1 (type data\logs\patch_check_log.txt & exit /b 1)
target\release\cube.exe gpu-check "%~1" --ctx 512 --tokens 32 --patch data\logs\patch_test.wpat >> data\logs\patch_check_log.txt 2>&1
type data\logs\patch_check_log.txt
