@echo off
title Sentiment Analyzer

echo ============================================
echo   Sentiment Analyzer — Starting Up
echo ============================================
echo.

:: Check Python
python --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python is not installed or not in PATH.
    echo Please install Python 3.8+ from https://python.org
    pause
    exit /b 1
)

:: Install dependencies
echo [1/2] Installing dependencies...
pip install flask pandas --quiet
if errorlevel 1 (
    echo [ERROR] Failed to install dependencies.
    pause
    exit /b 1
)

:: Run the app
echo [2/2] Starting server...
echo.
echo  Open your browser at:  http://localhost:5000
echo  Press Ctrl+C to stop the server
echo.
python app.py

pause
