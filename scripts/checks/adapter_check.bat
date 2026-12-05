@echo off
rem adapter_check.bat [HF_CHECKPOINT] [NATIVE_VAULT] [ARCH_FILE] - an architecture file on a real model, no transformers
rem   needed: pack the checkpoint with the file (graph engine), compare every tensor with the checkpoint, then run it
rem   against the native vault of the same model (logits token by token, greedy continuation).
rem   Defaults: D:\models\Qwen3-0.6B, D:\models\vault_qwen3-0_6b_huff, architectures\qwen3.json.
setlocal
cd /d "%~dp0..\.."
set "ROOT=%CD%\"
if not exist data\logs mkdir data\logs
if not exist data\test_vaults mkdir data\test_vaults
set "LOG=data\logs\adapter_check_log.txt"
set "CK=%~1"
if "%CK%"=="" set "CK=D:\models\Qwen3-0.6B"
set "NV=%~2"
if "%NV%"=="" set "NV=D:\models\vault_qwen3-0_6b_huff"
set "AR=%~3"
if "%AR%"=="" set "AR=architectures\qwen3.json"
set "GV=data\test_vaults\adapter_graph"
call "%ROOT%tools\storage_optimizer\find_py.bat"
if not defined PY (
  echo no Python found > "%LOG%"
  type "%LOG%"
  goto :end
)
echo [%date% %time%] %CK% with %AR%, against %NV% > "%LOG%"
echo [%time%] pack %CK% with %AR%
echo == pack --arch == >> "%LOG%"
target\release\cube.exe pack "%CK%" "%GV%" --arch "%AR%" >> "%LOG%" 2>&1
echo [%time%] verify-source
echo == verify-source == >> "%LOG%"
target\release\cube.exe verify-source "%GV%" "%CK%" >> "%LOG%" 2>&1
echo [%time%] graph engine vs native engine
echo == graph vault vs native vault == >> "%LOG%"
"%PY%" tools\adapter\compare_vaults.py target\release\cube.exe "%GV%" "%NV%" >> "%LOG%" 2>&1
echo [%time%] done >> "%LOG%"
type "%LOG%"
:end
if not defined CUBE_NOPAUSE pause
