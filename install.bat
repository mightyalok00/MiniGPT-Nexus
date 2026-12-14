@echo off
setlocal
cd /d "%~dp0"
if exist "uv.exe" set "PATH=%CD%;%PATH%"
where uv >nul 2>&1
if errorlevel 1 (
    py -3.12 -m pip install --user uv || goto fail
    set "UV=py -3.12 -m uv"
) else (
    set "UV=uv"
)
if not exist ".venv\Scripts\python.exe" %UV% venv --python 3.12 .venv || goto fail
set "PY=.venv\Scripts\python.exe"
"%PY%" -c "import sys;assert sys.version_info[:2]==(3,12)" || goto fail
%UV% pip install --python "%PY%" torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128 || goto fail
%UV% pip install --python "%PY%" -r requirements.txt || goto fail
"%PY%" -c "import torch;assert torch.cuda.is_available(), 'NVIDIA CUDA is required';print(torch.cuda.get_device_name())" || goto fail
if /i "%~1"=="desktop" (
    "%PY%" -c "import tkinter, nexus.desktop; tkinter.Tk().destroy()" || goto fail
    "%PY%" -m scripts.models qwen3 whisper hindi || goto fail
    exit /b 0
)
"%PY%" -m scripts.models || goto fail
echo Setup complete. Double-click start.bat.
pause
exit /b 0
:fail
echo Setup failed. Check Python 3.12, the NVIDIA driver, network and free space.
pause
exit /b 1
