@echo off
rem searxng_stop.bat - stop SearXNG and its WSL distro (frees its memory)
setlocal
cd /d "%~dp0..\.."
set "ROOT=%CD%\"
if not exist data\logs mkdir data\logs
wsl --terminate searxng
echo SearXNG stopped.
if not defined CUBE_NOPAUSE pause
