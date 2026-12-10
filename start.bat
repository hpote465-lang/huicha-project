@echo off
rem Huicha one-click launcher: runs start.ps1 (backend 8000 + frontend 5174).
rem Chinese messages live in start.ps1 (UTF-8 with BOM); keep this file ASCII-only.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0start.ps1" %*
echo.
pause
