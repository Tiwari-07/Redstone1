@echo off
title ISL Launcher
if not exist "%~dp0backend\requirements.txt" (
  echo.
  echo This file must be placed INSIDE the folder that contains "backend" and "frontend".
  echo Move it there and double-click it again.
  echo.
  pause
  exit /b
)
where python >nul 2>nul || (echo Python is not installed. Install Python 3.10+ from python.org ^(tick "Add Python to PATH"^). & pause & exit /b)
where npm >nul 2>nul || (echo Node.js is not installed. Install the LTS version from nodejs.org. & pause & exit /b)

echo Starting backend and frontend in two new windows...
start "ISL Backend" /D "%~dp0backend" cmd /k "(if not exist venv python -m venv venv) && venv\Scripts\activate.bat && pip install -r requirements.txt && (if not exist .env copy .env.example .env) && uvicorn app.main:app --port 8000"
start "ISL Frontend" /D "%~dp0frontend" cmd /k "npm install && (if not exist .env.local copy .env.example .env.local) && npm run dev"

echo Waiting for the servers (first run installs packages and can take a few minutes)...
echo When the Frontend window shows "Local: http://localhost:5173" you can open that link in Chrome.
timeout /t 5 >nul
pause
