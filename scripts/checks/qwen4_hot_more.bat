@echo off
rem qwen4_hot_more.bat [VAULT] [TOKENS] [GB] - more expert-use counts for the NVMe expert file, then rebuild it at the
rem   same size: four new chats (none of the earlier prompts, the held-out one or the bench one) add to
rem   data\expert_use\<vault>.json; cube hot-experts rebuilds with the ranking that serves more of the held-out reads.
rem   Then run qwen4_hot_bench.bat to compare with the bench before. About 6 minutes per chat, 2 to rebuild.
setlocal
cd /d "%~dp0..\.."
if not exist data\logs mkdir data\logs
set "LOG=data\logs\qwen4_hot_more_log.txt"
set "V=%~1"
if "%V%"=="" set "V=D:\models\vault_qwen4-35b-a3b_huff"
set "N=%~2"
if "%N%"=="" set "N=32"
set "GB=%~3"
if "%GB%"=="" set "GB=8"
set "HELD=data\expert_use\heldout_%~n1.json"
if "%~1"=="" set "HELD=data\expert_use\heldout_vault_qwen4-35b-a3b_huff.json"
set "C=target\release\cube.exe chat "%V%" --tools "" --no-think --greedy --max-new %N% --kv-cache-mb 0 --mode auto --expert-use"
echo [%date% %time%] %V%, %N% tokens per chat, %GB% GB > "%LOG%"
echo [%time%] 1/5 chat: history
echo == 1 == >> "%LOG%"
%C% --prompt "Summarise the causes of the French Revolution." >> "%LOG%" 2>&1
echo [%time%] 2/5 chat: code
echo == 2 == >> "%LOG%"
%C% --prompt "Write a JavaScript function that removes duplicates from an array." >> "%LOG%" 2>&1
echo [%time%] 3/5 chat: advice
echo == 3 == >> "%LOG%"
%C% --prompt "How should I prepare for a job interview?" >> "%LOG%" 2>&1
echo [%time%] 4/5 chat: science
echo == 4 == >> "%LOG%"
%C% --prompt "Explain photosynthesis in simple terms." >> "%LOG%" 2>&1
echo [%time%] 5/5 rebuild the NVMe expert file
echo == 5 rebuild == >> "%LOG%"
target\release\cube.exe hot-experts "%V%" --gb %GB% --cover "%HELD%" >> "%LOG%" 2>&1
target\release\cube.exe hot-experts "%V%" --gb %GB% --by auto --held "%HELD%" >> "%LOG%" 2>&1
echo [%time%] done >> "%LOG%"
type "%LOG%"
if not defined CUBE_NOPAUSE pause
