@echo off
chcp 65001 >nul
set PYTHONUTF8=1
if not exist "%~dp0ComfyUI_windows_portable\python_embeded\python.exe" (
  echo Run install.bat first.
  pause
  exit /b 1
)
"%~dp0ComfyUI_windows_portable\python_embeded\python.exe" -s "%~dp0studio\app.py"
pause
