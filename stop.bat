@echo off
rem Huicha one-click stopper: runs stop.ps1 (kills processes on ports 8000 / 5174).
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0stop.ps1" %*
echo.
pause
