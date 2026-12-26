@echo off
rem Installs Fluxxen on Windows. Safe to run again, for example after an update.
setlocal
cd /d "%~dp0"
set "PATH=%USERPROFILE%\.local\bin;%PATH%"

where uv >nul 2>nul
if errorlevel 1 (
  echo Installing uv, which manages Python for Fluxxen...
  powershell -NoProfile -ExecutionPolicy Bypass -Command "irm https://astral.sh/uv/install.ps1 | iex"
)
where uv >nul 2>nul
if errorlevel 1 (
  echo Could not install uv. Check your internet connection and try again.
  goto failed
)

if not exist ".venv\Scripts\python.exe" uv venv --python 3.12
if errorlevel 1 goto failed
".venv\Scripts\python.exe" scripts\install_packages.py
if errorlevel 1 goto failed

echo.
echo Fluxxen is installed. Double-click run.bat to start it.
if not defined FLUXXEN_NO_PAUSE pause
exit /b 0

:failed
echo.
echo Fluxxen is not installed yet. See the message above.
if not defined FLUXXEN_NO_PAUSE pause
exit /b 1
