@echo off
rem VISOR one-click launcher (Windows): opens the report and the live MuJoCo viewer.
rem   scripts\launch_all.bat --rebuild   reruns the full pipeline first
cd /d "%~dp0\.."
if exist .venv\Scripts\python.exe (set PY=.venv\Scripts\python.exe) else (set PY=python)
set PYTHONUTF8=1
%PY% scripts\launch_all.py %*
