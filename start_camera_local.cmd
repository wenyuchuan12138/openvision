@echo off
cd /d "%~dp0"
"%~dp0.venv\Scripts\python.exe" "%~dp0camera_local.py"
if errorlevel 1 pause
