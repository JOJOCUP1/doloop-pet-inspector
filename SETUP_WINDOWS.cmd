@echo off
cd /d "%~dp0"
python -m venv .venv
if errorlevel 1 goto fail
if exist "wheelhouse\*.whl" (
  ".venv\Scripts\python.exe" -m pip install --no-index --find-links wheelhouse -r requirements.txt
) else (
  ".venv\Scripts\python.exe" -m pip install -r requirements.txt
)
if errorlevel 1 goto fail
echo Ready. Open START_WINDOWS.cmd
pause
exit /b 0
:fail
echo Setup failed. See the error above; Python and matching wheels are required.
pause
exit /b 1
