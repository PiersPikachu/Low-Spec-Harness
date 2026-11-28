@echo off
rem searxng_uninstall.bat - stop SearXNG and remove its WSL distro "searxng" (frees its ~1.5 GB on C:).
rem   Keeps its settings: settings.yml, secret_key and limiter.toml are copied to data\searxng\saved first, and
rem   searxng_setup.bat installs those again next time. data\plugins\web_config.json keeps every setting except the two
rem   that point at the removed instance (searxng_url, searxng_wsl), which setup puts back. Writes data\logs\searxng_uninstall_log.txt.
setlocal EnableDelayedExpansion
rem wsl.exe reports errors as negative exit codes: every check is '!errorlevel! neq 0'
cd /d "%~dp0..\.."
set "ROOT=%CD%\"
if not exist data\logs mkdir data\logs
set "LOG=%ROOT%data\logs\searxng_uninstall_log.txt"
set "SAVED=%ROOT%data\searxng\saved"
echo searxng uninstall %DATE% %TIME% > "%LOG%"
where wsl >nul 2>&1
if !errorlevel! neq 0 (echo WSL is not available on this PC - nothing to remove >> "%LOG%" & goto :done)
wsl -d searxng -u root -- true <nul >nul 2>&1
if !errorlevel! neq 0 (echo no WSL distro named searxng - nothing to remove >> "%LOG%" & goto :webcfg)
echo Saving the SearXNG settings ...
if not exist "%SAVED%" mkdir "%SAVED%"
rem (no double quotes inside the sh -c text: cmd would end its quoting there)
wsl -d searxng -u root --cd "%SAVED%" -- sh -c "cp /etc/searxng/settings.yml /etc/searxng/secret_key /etc/searxng/limiter.toml . && ls -l" <nul >> "%LOG%" 2>&1
if not exist "%SAVED%\settings.yml" (echo could not save the settings - nothing removed, see above >> "%LOG%" & goto :done)
echo Stopping and removing the searxng distro ...
wsl --terminate searxng <nul >> "%LOG%" 2>&1
wsl --unregister searxng <nul >> "%LOG%" 2>&1
if !errorlevel! neq 0 (echo wsl --unregister failed - see above >> "%LOG%" & goto :done)
wsl -d searxng -u root -- true <nul >nul 2>&1
if !errorlevel! equ 0 (echo the searxng distro is still there - see above >> "%LOG%" & goto :done)
:webcfg
if exist "data\plugins\web_config.json" (
  powershell -NoProfile -Command "$p='data\plugins\web_config.json'; $c=Get-Content $p -Raw | ConvertFrom-Json; foreach ($k in 'searxng_url','searxng_wsl') { if ($c.PSObject.Properties[$k]) { $c.$k = '' } }; [IO.File]::WriteAllText((Resolve-Path $p), ($c | ConvertTo-Json -Depth 20)); 'web_config.json: searxng_url and searxng_wsl cleared (the web plugin uses its other search providers)'" >> "%LOG%" 2>&1
)
echo SEARXNG REMOVED - settings kept in %SAVED% >> "%LOG%"
:done
type "%LOG%"
echo.
echo Log saved to %LOG%
if not defined CUBE_NOPAUSE pause
