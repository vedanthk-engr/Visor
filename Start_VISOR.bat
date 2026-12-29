@echo off
title VISOR Mission Control
rem Double-click: Mission Control and MuJoCo. Real arm when it is plugged in, else the simulation. Everything else is in the window.
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (echo .venv is missing: VISOR is not installed in this folder. & pause & exit /b 1)
set PYTHONUTF8=1
echo Starting VISOR, about 20 seconds. Close the Mission Control window to stop everything.
.venv\Scripts\python.exe scripts\mission_control.py %*
if errorlevel 1 pause
