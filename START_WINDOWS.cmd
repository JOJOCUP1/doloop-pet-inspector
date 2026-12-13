@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo First run SETUP_WINDOWS.cmd. Python 3.12-3.14 is required; 3.14 was tested.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" run.py
if errorlevel 1 pause
