@echo off
rem qwen4_hot_setup.bat [VAULT] [TOKENS] [GB] - NVMe expert file for a Qwen4 vault on the USB drive:
rem   1-4 four chats (TOKENS tokens each) record which experts are read from disk (data\expert_use\<vault>.json)
rem   5   a fifth chat records the same into a held-out file (not used to choose the experts)
rem   6   cube hot-experts: the ranking (disk reads or uses) that serves more of the held-out reads picks up to GB
rem       of experts; they are copied to data\hot_experts\<vault>\ (checked against the vault's hashes; keeps 2 GB free)
rem   Counts add up over runs. About 6 minutes per chat from a USB disk, plus a few minutes to copy.
setlocal
cd /d "%~dp0..\.."
if not exist data\logs mkdir data\logs
set "LOG=data\logs\qwen4_hot_setup_log.txt"
set "V=%~1"
if "%V%"=="" set "V=D:\models\vault_qwen4-35b-a3b_huff"
set "N=%~2"
if "%N%"=="" set "N=32"
set "GB=%~3"
if "%GB%"=="" set "GB=5"
set "HELD=data\expert_use\heldout_%~n1.json"
if "%~1"=="" set "HELD=data\expert_use\heldout_vault_qwen4-35b-a3b_huff.json"
set "C=target\release\cube.exe chat "%V%" --tools "" --no-think --greedy --max-new %N% --kv-cache-mb 0 --mode auto"
echo [%date% %time%] %V%, %N% tokens per chat, up to %GB% GB > "%LOG%"
echo [%time%] 1/6 chat: explain
echo == 1 == >> "%LOG%"
%C% --expert-use --prompt "Explain how a refrigerator keeps food cold." >> "%LOG%" 2>&1
echo [%time%] 2/6 chat: code
echo == 2 == >> "%LOG%"
%C% --expert-use --prompt "Write a Python function that checks whether a string is a palindrome." >> "%LOG%" 2>&1
echo [%time%] 3/6 chat: story
echo == 3 == >> "%LOG%"
%C% --expert-use --prompt "Write a short story about a lighthouse keeper." >> "%LOG%" 2>&1
echo [%time%] 4/6 chat: maths
echo == 4 == >> "%LOG%"
%C% --expert-use --prompt "What is 17 times 23? Show your working." >> "%LOG%" 2>&1
echo [%time%] 5/6 chat: held out
echo == 5 held out == >> "%LOG%"
%C% --expert-use "%HELD%" --prompt "Give three tips for learning a new language." >> "%LOG%" 2>&1
echo [%time%] 6/6 build the NVMe expert file
echo == 6 build == >> "%LOG%"
target\release\cube.exe hot-experts "%V%" --gb %GB% --by auto --held "%HELD%" >> "%LOG%" 2>&1
echo [%time%] done >> "%LOG%"
type "%LOG%"
if not defined CUBE_NOPAUSE pause
