@echo off
setlocal
cd /d "%~dp0"
DoloopPET.exe --demo
if errorlevel 1 pause
