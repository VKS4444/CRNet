@echo off
rem CRNet one-click launcher: sets up Python once, then opens the dashboard with the Start game button.
cd /d "%~dp0"
set VENV=%LOCALAPPDATA%\crnet\venv
if not exist "%VENV%\Scripts\python.exe" (
  echo First run: creating Python environment in %VENV% ...
  py -3 -m venv "%VENV%" || (echo Python 3.11+ is required: https://www.python.org/downloads/ & pause & exit /b 1)
  "%VENV%\Scripts\python.exe" -m pip install --upgrade pip
  "%VENV%\Scripts\python.exe" -m pip install torch --index-url https://download.pytorch.org/whl/cu124
  "%VENV%\Scripts\python.exe" -m pip install -r requirements.txt
)
"%VENV%\Scripts\python.exe" -c "import subprocess,json;from crbot.config import load_config;c=load_config();subprocess.run([c.adb_path,'connect',c.device])"
start "" http://127.0.0.1:8050
"%VENV%\Scripts\python.exe" dashboard.py --port 8050
pause
