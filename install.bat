@echo off
rem Sets the app up on Windows: a private Python environment plus the libraries.
cd /d "%~dp0"
python -m venv .venv || goto :fail
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements.txt || goto :fail
call "%~dp0create_shortcut.bat" nopause
echo.
echo Installed. Double-click the "Tank Sediment" shortcut on your desktop, or run.bat in this folder.
pause
exit /b 0
:fail
echo.
echo Install failed. Check that Python 3.10 or newer is installed and added to PATH.
pause
exit /b 1
