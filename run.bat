@echo off
rem Starts the app. Drag photo files onto this file, or double-click it and answer the questions.
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
  echo Run install.bat first.
  pause
  exit /b 1
)
.venv\Scripts\python.exe -m tank_sediment --open-report %*
echo.
pause
