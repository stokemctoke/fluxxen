@echo off
rem Starts Fluxxen and opens it in your browser. Options are passed on, such as: run.bat --port 7861
setlocal
cd /d "%~dp0"
if not exist ".venv\.installed" call install.bat
if not exist ".venv\.installed" exit /b 1
".venv\Scripts\python.exe" launch.py --open %*
if errorlevel 1 if not defined FLUXXEN_NO_PAUSE pause
