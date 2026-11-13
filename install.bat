@echo off
rem Sets the app up on Windows: a private Python environment plus the libraries.
cd /d "%~dp0"
python -m venv .venv || goto :fail
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements.txt || goto :fail
echo.
echo Installed. Double-click run.bat, or drag photos onto it.
pause
exit /b 0
:fail
echo.
echo Install failed. Check that Python 3.10 or newer is installed and added to PATH.
pause
exit /b 1
