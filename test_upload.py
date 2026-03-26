@echo off
echo.
echo ========================================
echo Clinical Report Assistant - PDF Support
echo ========================================
echo.
echo Starting PDF-enabled voice assistant...
echo NOTE: This uses pdf_server.py (not python -m http.server)
echo.

REM Check if Python is available
python --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python is not installed or not in PATH
    echo Please install Python and try again
    pause
    exit /b 1
)

REM Start the PDF assistant
python start_pdf_assistant.py

pause
