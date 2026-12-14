@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Run install.bat first.
    pause
    exit /b 1
)
echo Open http://127.0.0.1:8537 when ready.
".venv\Scripts\python.exe" start.py
if errorlevel 1 pause
