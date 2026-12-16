@echo off
rem V.I.S.O.R. v3: Mission Control + MuJoCo viewer + report
cd /d "%~dp0\.."
if exist .venv\Scripts\python.exe (set PY=.venv\Scripts\python.exe) else (set PY=python)
set PYTHONUTF8=1
%PY% scripts\launch_v3.py %*
if errorlevel 1 pause
