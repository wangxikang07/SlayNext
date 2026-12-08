@echo off
title SlayNext AI - Live Visual Run (1280x720)
color 0A
echo ======================================================================
echo          SlayNext 3.0 Autonomous Agent - Live Game Monitor
echo ======================================================================
echo [*] Checking MCTS Search Server on port 18080...
netstat -ano | findstr 18080 >nul
if %errorlevel% neq 0 (
    echo [!] Warning: Search server not running on port 18080.
    echo [*] Starting search server in background...
    start /min "MCTS Search Server" cmd /c "cd /d C:\made_in_AI\slay && .venv\Scripts\python.exe scripts\search_server.py --port 18080"
    timeout /t 2 /nobreak >nul
) else (
    echo [+] Search server is active and listening on port 18080!
)

echo [*] Launching 2 Visual Runs Runner...
cd /d "C:\made_in_AI\slay"
.venv\Scripts\python.exe scripts\run_visual_2runs.py
pause
