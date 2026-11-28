@echo off
setlocal
cd /d "%~dp0"
rem Read-only measurements behind README.md. Needs CUBE_OPT_STATE = folder with translate_manifest.jsonl.
if not defined PY set "PY=python"
if not defined CUBE_OPT_STATE if not exist translate_manifest.jsonl (
  echo CUBE_OPT_STATE is not set and there is no translate_manifest.jsonl here.
  echo Set it to your optimizer state folder, e.g. set "CUBE_OPT_STATE=C:\path\to\state"
  if not defined CUBE_NOPAUSE pause
  exit /b 3
)
echo [%time%] measuring: sizes, layers, entropy, Hermes load time and RAM ...
"%PY%" measure_math.py > measure_math_log.txt 2>&1
set "RC=%errorlevel%"
type measure_math_log.txt
echo [%time%] done, exit %RC%. Report: measure_math_report.json in the state folder.
if not defined CUBE_NOPAUSE pause
exit /b %RC%
