@echo off
rem Double-click: starts the dashboard and opens it in the browser. Close the window to stop it.
rem On a new computer it first installs what is missing (it asks before), which is needed only once.
rem The classic console window is used because some programs close Windows Terminal while the server runs.
setlocal DisableDelayedExpansion
cd /d "%~dp0"
set "CON=%SystemRoot%\System32\conhost.exe"
if "%~1"=="window" goto run
if not exist "%CON%" goto run
start "" "%CON%" cmd /c .\start_dashboard.cmd window
exit /b

:run
title Exoplanet dashboard
if not exist prototype\server.py goto unpacked
set "NEED=requirements-dashboard.txt"
set "HAS=import sys;from importlib.util import find_spec as f;sys.exit(not all(map(f,('numpy','pandas','scipy','sklearn','xgboost','torch','astropy','requests'))))"
set "FITS=import sys,sysconfig;sys.exit(not((3,12)<=sys.version_info[:2]<=(3,14) and sysconfig.get_platform()=='win-amd64'))"

rem 1. The private environment made by an earlier start.
set PY=.venv\Scripts\python.exe
fc /b "%NEED%" .venv\ready.txt >nul 2>&1 && %PY% -c "%HAS%" >nul 2>&1 && goto start

rem 2. A Python that already has the packages.
for %%P in ("python" "py -3") do (
  set PY=%%~P
  %%~P -c "%HAS%" >nul 2>&1 && goto start
)

rem 3. Prepare this computer.
call :find
echo.
echo  The dashboard needs a few free programs that this computer does not have yet:
echo.
if not defined BASE echo    - Python 3.13, from python.org, for your user account only
echo    - the Python packages of the dashboard, from pypi.org, in the folder .venv here
echo.
echo  This happens only once. It downloads about 300 MB, needs about 1.5 GB of disk space
echo  and takes a few minutes. To remove the packages later, delete the folder .venv.
echo.
choice /c YN /m " Install them now"
if errorlevel 2 exit /b 1
if defined BASE goto packages

echo.
echo  Step 1 of 2: installing Python 3.13
where winget >nul 2>&1 || goto nopython
winget install --id Python.Python.3.13 --exact --source winget --scope user --architecture x64 --silent --accept-source-agreements --accept-package-agreements
call :find
if not defined BASE goto nopython

:packages
echo.
echo  Step 2 of 2: installing the packages. The largest one, torch, takes the longest.
echo  After the line "Installing collected packages" nothing moves for some minutes. That is normal.
echo.
%BASE% -m venv --clear .venv || goto failed
.venv\Scripts\python.exe -m pip install --disable-pip-version-check --no-cache-dir --only-binary :all: -r "%NEED%" || goto failed
rem A new Windows lacks these files of Microsoft. They come with the package msvc-runtime, but torch looks only in its own folder.
for %%F in (msvcp140 vcruntime140_threads vcomp140) do for %%D in (torch xgboost) do copy /y .venv\%%F.dll .venv\Lib\site-packages\%%D\lib\ >nul || goto failed
.venv\Scripts\python.exe -c "import torch, xgboost" || goto failed
copy /y "%NEED%" .venv\ready.txt >nul
set PY=.venv\Scripts\python.exe
echo.
echo  Everything is ready.
echo.

:start
%PY% -W ignore prototype\server.py --open
if errorlevel 1 pause
exit /b

rem Finds a suitable Python: version 3.12 to 3.14, 64 bit. An installer started from here does
rem not change the search path of this window, so its usual folder is tried as well.
:find
set BASE=
for %%P in ("python" "py -3.13" "py -3.14" "py -3.12") do if not defined BASE %%~P -c "%FITS%" >nul 2>&1 && set BASE=%%~P
for %%V in (313 314 312) do if not defined BASE "%LOCALAPPDATA%\Programs\Python\Python%%V\python.exe" -c "%FITS%" >nul 2>&1 && set BASE="%LOCALAPPDATA%\Programs\Python\Python%%V\python.exe"
exit /b

:unpacked
echo  The other files of the project are missing next to this file.
echo  If you opened it inside a ZIP file, right-click the ZIP, choose "Extract All" and start it from there.
goto stop

:nopython
echo.
echo  Python could not be installed automatically. Please install Python 3.13 (64 bit) from
echo  https://www.python.org/downloads/windows/ and then double-click this file again.
goto stop

:failed
echo.
echo  The installation did not finish. Check the internet connection and the free disk space,
echo  then double-click this file again. If the messages above mention a path that is too long,
echo  move the project to a short folder such as C:\exoplanet first.

:stop
echo.
pause
exit /b 1
