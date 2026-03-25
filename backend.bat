@echo off
title Skin Disease Detection — Backend
echo ============================================
echo   Starting FastAPI Backend (port 8000)
echo ============================================
echo.

cd /d "%~dp0"

:: Activate venv if it exists
if exist ".venv\Scripts\activate.bat" (
    call .venv\Scripts\activate.bat
)

uvicorn backend.main:app --reload --reload-dir backend --port 8000

pause
