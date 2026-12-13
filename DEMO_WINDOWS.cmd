@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo First run SETUP_WINDOWS.cmd.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" run.py --demo
if errorlevel 1 pause
