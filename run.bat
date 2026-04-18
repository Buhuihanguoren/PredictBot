@echo off
rem ============================================================
rem  PredictBot — launch the web UI at http://localhost:7860
rem ============================================================
rem  First time? Run install.bat instead.
rem ============================================================

cd /d "%~dp0"

if not exist .venv\Scripts\python.exe (
    echo ERROR: .venv not found.
    echo        Run install.bat first to set up PredictBot.
    pause
    exit /b 1
)

if not exist tools\llamacpp\llama-server.exe (
    echo ERROR: llama-server.exe not found.
    echo        Run install.bat first to download it.
    pause
    exit /b 1
)

call .venv\Scripts\activate.bat

echo.
echo ============================================================
echo  PredictBot Web UI starting...
echo  A browser tab will open at http://localhost:7860
echo  Press Ctrl+C in this window to stop the server.
echo ============================================================
echo.

python -m predictbot web

pause
