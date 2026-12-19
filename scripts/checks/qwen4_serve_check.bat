@echo off
rem qwen4_serve_check.bat [VAULT] [TOKENS] - run a packed Qwen4 vault: N greedy tokens over the serve protocol (raw
rem   token ids, timing line, exit code), then the same length as text through `cube chat`. Default vault:
rem   data\vaults\vault_qwen4-35b-a3b-mlx-4bit_huff, 64 tokens. Log: data\logs\qwen4_serve_check_log.txt
setlocal
cd /d "%~dp0..\.."
set "ROOT=%CD%\"
if not exist data\logs mkdir data\logs
set "LOG=data\logs\qwen4_serve_check_log.txt"
set "V=%~1"
if "%V%"=="" set "V=data\vaults\vault_qwen4-35b-a3b-mlx-4bit_huff"
set "N=%~2"
if "%N%"=="" set "N=64"
echo qwen4_serve_check %date% %time%  vault=%V%  tokens=%N% > "%LOG%"
if not exist "%V%\vault.cv8" if not exist "%V%\vault.idx" (
  echo no vault at %V% >> "%LOG%"
  goto :end
)
echo [%time%] 1/2 serve: %N% greedy tokens (prompt: "The three primary colors of light are", Qwen4 token ids)
echo == serve: %N% greedy tokens == >> "%LOG%"
(echo GEN %N% 0 1 0 0 7& echo 760 2250 5839 7736 314 3000 513& echo QUIT) > "%TEMP%\q4serve_gen.txt"
rem serve writes to its own files: two processes appending to the log at once makes cmd drop one of them
target\release\cube.exe serve "%V%" --ctx 512 < "%TEMP%\q4serve_gen.txt" > "%TEMP%\q4serve_out.txt" 2> "%TEMP%\q4serve_err.txt"
set "RC=%errorlevel%"
type "%TEMP%\q4serve_out.txt" >> "%LOG%"
type "%TEMP%\q4serve_err.txt" >> "%LOG%"
echo serve exit code %RC% >> "%LOG%"
echo [%time%]   serve exit code %RC%
echo [%time%] 2/2 chat: the same length as text
echo == chat: greedy, %N% tokens == >> "%LOG%"
target\release\cube.exe chat "%V%" --prompt "Explain in two sentences why the sky is blue." --greedy --no-think --max-new %N% >> "%LOG%" 2>&1
echo chat exit code %errorlevel% >> "%LOG%"
echo [%time%] done
:end
type "%LOG%"
if not defined CUBE_NOPAUSE pause
