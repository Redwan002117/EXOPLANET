@echo off
title Exoplanet training
rem Keeps the training running. The Windows task "Exoplanet auto-train" starts this at sign-in and every week;
rem if training is already running, it ends at once. To stop training, create the file auto\STOP.
cd /d "%~dp0"
if not exist auto mkdir auto
echo Exoplanet training is running. You can minimise this window; closing it stops the training.
echo Finished trials are saved. Progress: auto\weekly.log
echo ==== %date% %time% >> auto\weekly.log
"C:\Python314\python.exe" -u -W ignore src\keep_training.py >> auto\weekly.log 2>&1
