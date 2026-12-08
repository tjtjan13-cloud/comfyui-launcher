@echo off
REM ComfyUI Launcher - double-click to start ComfyUI on Windows.
REM First run: creates a virtual environment, installs dependencies,
REM clones ComfyUI, then starts the server and opens the browser.
title ComfyUI Launcher
cd /d "%~dp0"
REM Enlarge the console scrollback buffer to the maximum (9999 lines)
REM so the complete startup log can be scrolled back and viewed in
REM this window. Harmless if it fails (e.g. Windows Terminal, which
REM uses its own history-size setting instead).
mode con: lines=9999 >nul 2>&1
python launcher.py %*
if errorlevel 1 (
    echo.
    echo The launcher stopped with an error. See the messages above,
    echo or open the complete log in the logs folder.
    pause
)
