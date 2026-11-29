@echo off
rem VibeForma uninstaller.
rem Runs uninstall.py with a Python installed outside the install folder when
rem one is there: Windows keeps .venv\Scripts\python.exe locked while it runs,
rem and .venv then cannot be removed. The venv python is the last resort.
rem
rem uninstall.py is told about the batch with --from-batch and does not delete
rem this file: cmd.exe reads a batch line by line, so removing it before the
rem end kills the pause and the exit code. The pause and the exit run on every
rem outcome; only after a success the launcher hands its own removal to a
rem short detached PowerShell, which also removes the folder when it is empty.
setlocal
set "DIR=%~dp0"
cd /d "%TEMP%"
set "PY="
py -3 -c "import sys" >nul 2>nul
if not errorlevel 1 set "PY=py -3"
if not defined PY (
  python -c "import sys" >nul 2>nul
  if not errorlevel 1 set "PY=python"
)
if not defined PY (
  set "PY="%DIR%.venv\Scripts\python.exe""
)
%PY% "%DIR%uninstall.py" --from-batch %*
set "RC=%errorlevel%"
echo.
pause
if "%RC%"=="0" start "VibeForma cleanup" /min powershell -NoProfile -WindowStyle Hidden -ExecutionPolicy Bypass -Command "Start-Sleep 3; Remove-Item -LiteralPath '%~f0', '%~dp0.' -Force -ErrorAction SilentlyContinue"
exit /b %RC%
