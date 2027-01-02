@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"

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
    where winget >nul 2>nul
    if errorlevel 1 (
        echo Python 3.10 or newer was not found, and winget is unavailable.
        echo Install Python from https://www.python.org/downloads/ and rerun this script.
        pause
        exit /b 1
    )
    echo Installing Python 3.12 for the current Windows user with winget...
    winget install --id Python.Python.3.12 --exact --scope user --accept-package-agreements --accept-source-agreements
    if errorlevel 1 goto :python_install_failed
    set "PYTHON="%LocalAppData%\Programs\Python\Python312\python.exe""
    if not exist "%LocalAppData%\Programs\Python\Python312\python.exe" goto :python_install_failed
)

echo Creating virtual environment .venv...
%PYTHON% -m venv .venv
if errorlevel 1 goto :failed

echo Installing Rift Prism Engine dependencies...
".venv\Scripts\python.exe" -m pip install --upgrade pip
if errorlevel 1 goto :failed
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto :failed
echo Done. Run the game with run_game.bat
pause
exit /b 0

:failed
echo Dependency installation failed. Check the error above and your Python installation.
pause
exit /b 1

:python_install_failed
echo Automatic Python installation failed. Install Python 3.10 or newer and rerun this script.
pause
exit /b 1
