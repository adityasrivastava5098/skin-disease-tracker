@echo off
title Skin Disease Detection — Frontend
echo ============================================
echo   Starting React Frontend (port 5173)
echo ============================================
echo.

cd /d "%~dp0frontend"

:: Install dependencies if node_modules is missing
if not exist "node_modules" (
    echo Installing dependencies...
    npm install
)

npx vite --port 5173

pause
