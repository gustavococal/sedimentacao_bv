@echo off
rem Puts a "Tank Sediment" shortcut on the desktop. Double-click the shortcut to open the app.
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -Command "$s=(New-Object -ComObject WScript.Shell).CreateShortcut([IO.Path]::Combine([Environment]::GetFolderPath('Desktop'),'Tank Sediment.lnk')); $s.TargetPath=(Join-Path (Get-Location).Path 'run.bat'); $s.Arguments=''; $s.WorkingDirectory=(Get-Location).Path; $s.Description='Tank sediment analyzer'; $s.Save()"
if errorlevel 1 (
  echo Could not create the desktop shortcut. Double-click run.bat in this folder instead.
) else (
  echo A shortcut named "Tank Sediment" is now on your desktop.
)
if "%~1"=="" pause
