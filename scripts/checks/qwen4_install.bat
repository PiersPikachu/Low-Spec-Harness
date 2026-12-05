@echo off
rem qwen4_install.bat [DOWNLOAD_DIR] [VAULT_DIR] - Qwen/Qwen4-35B-A3B (text) into a lossless vault, then a first reply.
rem   1. download: weights, configs, tokenizer (113.6 GB; resumable - run the bat again and it continues)
rem   2. pack: lossless huffman4 vault (about 75 GB; skipped when the vault is complete)
rem   3. verify-source: every tensor of the vault against the checkpoint, bit for bit (set QWEN4_SKIP_VERIFY=1 to skip)
rem   4. the settings the app would pick, and one greedy reply with no tools (a short prompt: every pass of a prompt
rem      reads the experts its tokens use - from a USB disk that is minutes)
rem   Defaults: D:\models\Qwen4-35B-A3B and D:\models\vault_qwen4-35b-a3b_huff (the big drive; about 190 GB in all).
rem   The checkpoint is not deleted afterwards - delete it yourself once the vault is checked.
setlocal
cd /d "%~dp0..\.."
set "ROOT=%CD%\"
if not exist data\logs mkdir data\logs
set "LOG=data\logs\qwen4_install_log.txt"
set "DL=%~1"
if "%DL%"=="" set "DL=D:\models\Qwen4-35B-A3B"
set "V=%~2"
if "%V%"=="" set "V=D:\models\vault_qwen4-35b-a3b_huff"
set "CUBE=target\release\cube.exe"
if not exist "%CUBE%" (
  echo %CUBE% missing: run build.bat first
  goto :end
)
echo [%date% %time%] qwen4_install: %DL% -^> %V% > "%LOG%"

echo [%time%] 1/4 download Qwen/Qwen4-35B-A3B to %DL% (113.6 GB; progress below; Ctrl+C and run again to resume)
echo == download == >> "%LOG%"
"%CUBE%" download Qwen/Qwen4-35B-A3B "%DL%" >> "%LOG%"
if errorlevel 1 (
  echo download stopped - run the bat again to resume >> "%LOG%"
  echo [%time%] download stopped - run the bat again to resume
  goto :show
)

if exist "%V%\vault.cv8" (
  echo [%time%] 2/4 vault already packed: %V% ^(delete the folder to pack again^)
  echo == pack: already packed == >> "%LOG%"
) else (
  echo [%time%] 2/4 pack into %V% ^(about an hour; stream counter below^)
  echo == pack == >> "%LOG%"
  "%CUBE%" pack "%DL%" "%V%" >> "%LOG%"
  if errorlevel 1 (
    echo pack FAILED >> "%LOG%"
    echo [%time%] pack FAILED - see %LOG%
    goto :show
  )
)

if defined QWEN4_SKIP_VERIFY (
  echo == verify-source: skipped ^(QWEN4_SKIP_VERIFY^) == >> "%LOG%"
) else (
  echo [%time%] 3/4 verify-source ^(reads the checkpoint and the vault again; progress every few seconds^)
  echo == verify-source == >> "%LOG%"
  "%CUBE%" verify-source "%V%" "%DL%" >> "%LOG%"
  if errorlevel 1 (
    echo [%time%] verify-source FAILED - see %LOG%
    goto :show
  )
)

echo [%time%] 4/4 settings and a first reply (greedy, no tools, thinking off; several minutes from a USB disk, output in the log)
echo == recommend == >> "%LOG%"
"%CUBE%" recommend "%V%" >> "%LOG%" 2>&1
echo == chat: What is the capital of France? == >> "%LOG%"
"%CUBE%" chat "%V%" --prompt "What is the capital of France? Answer in one sentence." --tools "" --no-think --greedy --max-new 24 >> "%LOG%" 2>&1
echo [%time%] done >> "%LOG%"
echo [%time%] done

:show
type "%LOG%"
:end
if not defined CUBE_NOPAUSE pause
