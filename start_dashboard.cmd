@echo off
rem Double-click: starts the dashboard and opens it in the browser. Close the window to stop it.
rem The classic console window is used because some programs close Windows Terminal while the server runs.
cd /d "%~dp0"
set "CON=%SystemRoot%\System32\conhost.exe"
if "%~1"=="window" goto run
if not exist "%CON%" goto run
start "" "%CON%" cmd /c .\start_dashboard.cmd window
exit /b
:run
title Exoplanet dashboard
set "PY=python"
%PY% -c "" >nul 2>&1 || set "PY=py -3"
%PY% -c "" >nul 2>&1 || (
  echo Python is not installed. Get it from https://www.python.org/downloads/ and tick "Add Python to PATH".
  pause
  exit /b 1
)
%PY% -W ignore prototype\server.py --open
if errorlevel 1 pause
