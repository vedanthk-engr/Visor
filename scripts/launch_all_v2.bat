@echo off
rem V.I.S.O.R. v2 launcher (Windows): Mission Control + live MuJoCo viewer + report_v2.html
cd /d "%~dp0\.."
if exist .venv\Scripts\python.exe (set PY=.venv\Scripts\python.exe) else (set PY=python)
set PYTHONUTF8=1
%PY% scripts\launch_all_v2.py %*
