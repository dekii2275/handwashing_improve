@echo off
setlocal
set "PYTHONUTF8=1"
set "PYTHONUNBUFFERED=1"
set "PYTHONDONTWRITEBYTECODE=1"
set "YOLO_CONFIG_DIR=%~dp0.venv-wilor\ultralytics"
set "MPLCONFIGDIR=%~dp0.venv-wilor\matplotlib"
set "MPLBACKEND=Agg"
set "PYOPENGL_PLATFORM=win32"
set "TORCH_HOME=%~dp0.venv-wilor\torch-cache"
set "HF_HOME=%~dp0.venv-wilor\huggingface"
if not exist "%~dp0.venv-wilor\python.exe" (
  echo Missing isolated WiLoR environment. See integrations/wilor/README.md.
  exit /b 1
)
"%~dp0.venv-wilor\python.exe" -B %*
exit /b %errorlevel%
