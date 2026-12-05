@echo off
rem venv_setup.bat - the Python environment for the adapter's parity gate, inside the harness folder (.venv):
rem   torch (CPU build, from download.pytorch.org) and transformers 5.26.0 - the version the shipped architecture files
rem   were gated with. About 1 GB on disk; nothing is installed outside this folder. Run it again to repair or update.
rem   Remove: delete the .venv folder.
setlocal
cd /d "%~dp0..\.."
set "ROOT=%CD%\"
if not exist data\logs mkdir data\logs
set "LOG=data\logs\adapter_venv_log.txt"
rem a released Python 3.10 or newer (pip refuses transformers on a pre-release such as 3.10.0rc2): the py launcher's
rem newest first, then the Python the other tools use
set "VPY="
for %%V in (3.13 3.12 3.11 3.10) do if not defined VPY (
  py -%%V -c "import sys; sys.exit(0 if sys.version_info.releaselevel == 'final' else 1)" >nul 2>&1 && set "VPY=py -%%V"
)
if not defined VPY (
  call "%ROOT%tools\storage_optimizer\find_py.bat"
)
if not defined VPY if defined PY (
  "%PY%" -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) and sys.version_info.releaselevel == 'final' else 1)" >nul 2>&1 && set VPY="%PY%"
)
if not defined VPY (
  echo no released Python 3.10 or newer found: install one from python.org > "%LOG%"
  type "%LOG%"
  goto :end
)
echo [%date% %time%] Python: %VPY% > "%LOG%"
%VPY% --version >> "%LOG%" 2>&1
if not exist .venv\Scripts\python.exe (
  echo [%time%] 1/4 creating .venv
  %VPY% -m venv .venv >> "%LOG%" 2>&1
)
if not exist .venv\Scripts\python.exe (
  echo [%time%] could not create .venv - see %LOG%
  goto :show
)
echo [%time%] 2/4 updating pip
.venv\Scripts\python.exe -m pip install --upgrade pip >> "%LOG%" 2>&1
echo [%time%] 3/4 torch, CPU build (about 200 MB download)
.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu >> "%LOG%" 2>&1
echo [%time%] 4/4 transformers 5.26.0
.venv\Scripts\python.exe -m pip install "transformers==5.26.0" >> "%LOG%" 2>&1
echo == check == >> "%LOG%"
.venv\Scripts\python.exe -c "import torch, transformers; print('torch', torch.__version__, '/ transformers', transformers.__version__, ': venv ready')" >> "%LOG%" 2>&1
:show
type "%LOG%"
:end
if not defined CUBE_NOPAUSE pause
