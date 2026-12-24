@echo off
rem Keeps the training running. The Windows task "Exoplanet auto-train" starts this every week;
rem if training is already running, it ends at once. To stop training, create the file auto\STOP.
cd /d "%~dp0"
if not exist auto mkdir auto
echo ==== %date% %time% >> auto\weekly.log
"C:\Python314\python.exe" -u -W ignore src\keep_training.py >> auto\weekly.log 2>&1
