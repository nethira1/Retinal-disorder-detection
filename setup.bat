@echo off
echo ==========================================
echo   Retinal OCT Detection - Setup Script
echo ==========================================
echo.

REM Check if Python is installed
python --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python is not installed or not in PATH
    echo Please install Python 3.9+ from https://python.org
    pause
    exit /b 1
)

echo [1/4] Python found!
python --version
echo.

REM Upgrade pip
echo [2/4] Upgrading pip...
python -m pip install --upgrade pip
echo.

REM Install requirements
echo [3/4] Installing dependencies...
echo This may take 10-20 minutes...
pip install -r requirements.txt
echo.

REM Check if dataset exists
echo [4/4] Checking dataset...
if exist "dataset\train\AMD" (
    echo Dataset found! Ready to train.
    echo.
    echo ==========================================
    echo   Setup Complete!
    echo ==========================================
    echo.
    echo Next steps:
    echo   1. Run: python train.py
    echo   2. After training: python app.py
    echo   3. Open: http://127.0.0.1:5000
    echo.
) else (
    echo WARNING: Dataset not found!
    echo.
    echo Please download the dataset from:
    echo https://www.kaggle.com/datasets/obulisainaren/retinal-oct-c8
    echo.
    echo Extract and place train/val/test folders in dataset/
    echo.
)

pause
