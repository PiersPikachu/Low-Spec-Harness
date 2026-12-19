@echo off
rem qwen4_mlx_get.bat [SRC_DIR] [VAULT_DIR] - Qwen4-35B-A3B as unsloth's MLX 4-bit release (mixed 4/5/8-bit, 35.4 GB):
rem   download it, pack it into a vault (the MLX codes, scales and biases kept byte for byte: MLXA), compare every
rem   tensor with the download, then time 64 greedy tokens. Log: data\logs\qwen4_mlx_get_log.txt
rem   Space: ~35.4 GB download + ~35 GB vault. Put both on the NVMe (C:), not the USB disk (the engine reads the vault
rem   every token). After "0 mismatches" the download is no longer needed: delete SRC_DIR yourself if you want the space.
rem   Run scripts\checks\qwen4_mlx_check.bat first (tiny fixture, a minute).
setlocal
cd /d "%~dp0.."
if not exist data\logs mkdir data\logs
if not exist data\vaults mkdir data\vaults
if not exist data\models mkdir data\models
set "SRC=%~1"
if "%SRC%"=="" set "SRC=data\models\Qwen4-35B-A3B-MLX-4bit"
set "V=%~2"
if "%V%"=="" set "V=data\vaults\qwen4-35b-a3b-mlx4"
set "LOG=data\logs\qwen4_mlx_get_log.txt"
echo qwen4_mlx_get %DATE% %TIME%  src=%SRC%  vault=%V% > "%LOG%"
echo [%time%] download unsloth/Qwen4-35B-A3B-MLX-4bit -^> %SRC% (35.4 GB, resumable)
target\release\cube.exe download unsloth/Qwen4-35B-A3B-MLX-4bit "%SRC%" >> "%LOG%" 2>&1 || goto :fail
echo [%time%] pack -^> %V%
echo == pack == >> "%LOG%"
target\release\cube.exe pack "%SRC%" "%V%" >> "%LOG%" 2>&1 || goto :fail
echo [%time%] verify-source (reads both copies once)
echo == verify-source == >> "%LOG%"
target\release\cube.exe verify-source "%V%" "%SRC%" >> "%LOG%" 2>&1 || goto :fail
findstr /c:" 0 mismatches" "%LOG%" >nul || goto :fail
echo [%time%] 64 greedy tokens (prompt: "The three primary colors of light are", default RAM / expert cache settings)
echo == serve: 64 greedy tokens == >> "%LOG%"
(echo GEN 64 0 1 0 0 7& echo 760 2250 5839 7736 314 3000 513& echo QUIT) > "%TEMP%\q4mlx_gen.txt"
rem serve writes to its own files: two processes appending to the log at once makes cmd drop one of them
target\release\cube.exe serve "%V%" --ctx 512 < "%TEMP%\q4mlx_gen.txt" > "%TEMP%\q4mlx_out.txt" 2> "%TEMP%\q4mlx_err.txt"
set "RC=%errorlevel%"
type "%TEMP%\q4mlx_out.txt" >> "%LOG%"
type "%TEMP%\q4mlx_err.txt" >> "%LOG%"
echo serve exit code %RC% >> "%LOG%"
echo [%time%] done
type "%LOG%"
if not defined CUBE_NOPAUSE pause
exit /b 0
:fail
echo FAILED >> "%LOG%"
type "%LOG%"
if not defined CUBE_NOPAUSE pause
exit /b 1
