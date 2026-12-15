@echo off
setlocal
set "PYTHONUTF8=1"
set "PYTHONUNBUFFERED=1"
if exist "%~dp0.runtime\python311\python.exe" goto portable
if exist "%~dp0.venv\Scripts\python.exe" goto venv
echo Python 3.11 not found. See README.md for environment setup.
exit /b 1

:portable
"%~dp0.runtime\python311\python.exe" %*
exit /b %errorlevel%

:venv
"%~dp0.venv\Scripts\python.exe" %*
exit /b %errorlevel%
