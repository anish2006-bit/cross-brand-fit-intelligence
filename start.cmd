@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Missing .venv. Follow the README installation steps first.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" -u scripts\start_local.py %*
if errorlevel 1 (
  echo Startup failed. Check the message above.
  if "%~1"=="" pause
  exit /b 1
)
