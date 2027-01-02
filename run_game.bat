@echo off
setlocal EnableDelayedExpansion
chcp 65001 >nul
cd /d "%~dp0"

if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>nul
    if errorlevel 1 (
        echo The Python environment in .venv requires Python 3.10 or newer.
        pause
        exit /b 1
    )
    ".venv\Scripts\python.exe" main.py %*
) else (
    set "PYTHON="
    where py >nul 2>nul
    if not errorlevel 1 (
        py -3 -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>nul
        if not errorlevel 1 set "PYTHON=py -3"
    )
    if not defined PYTHON (
        where python >nul 2>nul
        if not errorlevel 1 (
            python -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>nul
            if not errorlevel 1 set "PYTHON=python"
        )
    )
    if not defined PYTHON (
        echo Python 3.10 or newer was not found. Install Python and try again.
        pause
        exit /b 1
    )
    !PYTHON! main.py %*
)
if errorlevel 1 (
    echo Game exited with an error. Check that dependencies are installed.
    pause
    exit /b 1
)
pause
