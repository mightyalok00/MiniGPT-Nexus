@echo off
setlocal
cd /d "%~dp0"
if not exist ".desktop-ready" (
    call install.bat desktop || exit /b 1
    >.desktop-ready echo 2.0.0
)
start "" ".venv\Scripts\pythonw.exe" -m nexus.desktop
