@echo off
rem One automatic retraining cycle. Started weekly by the Windows task "Exoplanet auto-train".
cd /d "%~dp0"
if not exist auto mkdir auto
echo ==== %date% %time% >> auto\weekly.log
"C:\Python314\python.exe" -u src\auto_train.py --grow 50 --trials 10 --threads 6 >> auto\weekly.log 2>&1
