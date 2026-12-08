@echo off
setlocal
title SlayNext 3.0 Training Monitor
cd /d "%~dp0"

set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" (
    set "PY=python"
)

if not "%1"=="" (
    "%PY%" tools\train_status.py %*
    if errorlevel 1 pause
    exit /b %errorlevel%
)

:MENU
cls
"%PY%" tools\train_status.py --once
echo.
echo ======================================================================
echo  [1] Refresh Snapshot  [2] Live Watch (--watch)  [3] Web UI (--web)  [4] Exit
echo ======================================================================
set /p choice="Select option [1/2/3/4] (default 1, or close window): "

if "%choice%"=="2" (
    "%PY%" tools\train_status.py --watch
    pause
    goto MENU
)
if "%choice%"=="3" (
    echo [INFO] Starting Web Dashboard server...
    "%PY%" tools\train_status.py --web
    pause
    goto MENU
)
if "%choice%"=="4" (
    exit /b 0
)
goto MENU
