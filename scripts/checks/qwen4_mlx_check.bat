@echo off
rem qwen4_mlx_check.bat - the MLX affine (MLXA) path on the tiny MLX fixture (tools\qwen4\fixture_mlx, made by
rem   tools\qwen4\make_mlx.py in the unsloth Qwen4-35B-A3B-MLX-4bit layout: mixed 3/4/5/6/8-bit codes, switch_mlp
rem   experts, n-gram shards, channels-last conv1d): pack it, compare every tensor byte for byte with the release, run
rem   the engine against ref_numpy's float64 logits (fixture_mlx\golden.json) in RAM and streamed, then time the MLXA
rem   matvec kernels against huff4 on this CPU. Needs Python (no packages) and cargo (for the kernel timing).
setlocal
cd /d "%~dp0..\.."
set "ROOT=%CD%\"
if not exist data\logs mkdir data\logs
if not exist data\test_vaults mkdir data\test_vaults
set "LOG=data\logs\qwen4_mlx_check_log.txt"
set "V=data\test_vaults\tiny_qwen4_mlx"
set "FX=tools\qwen4\fixture_mlx"
call "%ROOT%tools\storage_optimizer\find_py.bat"
if not defined PY (
  echo no Python found > "%LOG%"
  type "%LOG%"
  goto :end
)
echo [%time%] pack %FX% -^> %V%
echo == pack == > "%LOG%"
target\release\cube.exe pack "%FX%" "%V%" >> "%LOG%" 2>&1
echo [%time%] verify-source
echo == verify-source (every MLXA blob byte for byte) == >> "%LOG%"
target\release\cube.exe verify-source "%V%" "%FX%" >> "%LOG%" 2>&1
echo [%time%] parity (default RAM)
echo == parity: default RAM == >> "%LOG%"
"%PY%" tools\adapter\parity.py target\release\cube.exe "%V%" "%FX%\golden.json" >> "%LOG%" 2>&1
echo [%time%] parity (streamed, 3 expert slots)
echo == parity: streamed weights, 3-slot expert cache == >> "%LOG%"
"%PY%" tools\adapter\parity.py target\release\cube.exe "%V%" "%FX%\golden.json" --resident-mb 0 --expert-mb 0.001 >> "%LOG%" 2>&1
echo [%time%] mlx-lm layout fixture: pack, verify-source, parity (folded norms, per-head n-gram tables, merged inject)
set "V2=data\test_vaults\tiny_qwen4_mlxlm"
set "FX2=tools\qwen4\fixture_mlxlm"
echo == mlx-lm layout: pack == >> "%LOG%"
target\release\cube.exe pack "%FX2%" "%V2%" >> "%LOG%" 2>&1
echo == mlx-lm layout: verify-source == >> "%LOG%"
target\release\cube.exe verify-source "%V2%" "%FX2%" >> "%LOG%" 2>&1
echo == mlx-lm layout: parity, default RAM == >> "%LOG%"
"%PY%" tools\adapter\parity.py target\release\cube.exe "%V2%" "%FX2%\golden.json" >> "%LOG%" 2>&1
echo == mlx-lm layout: parity, streamed weights, 3-slot expert cache == >> "%LOG%"
"%PY%" tools\adapter\parity.py target\release\cube.exe "%V2%" "%FX2%\golden.json" --resident-mb 0 --expert-mb 0.001 >> "%LOG%" 2>&1
echo [%time%] MLXA kernel timing (8 threads)
echo == mlxbench: ns per weight, MLXA vs huff4, Qwen4-35B expert shapes == >> "%LOG%"
cargo run --release -q -p cube-engine --example mlxbench -- 8 >> "%LOG%" 2>&1
echo [%time%] done
type "%LOG%"
:end
if not defined CUBE_NOPAUSE pause
