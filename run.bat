@echo off
echo ==========================================
echo   Retinal OCT Detection - Quick Start
echo ==========================================
echo.

if not exist "retinal_model.keras" (
    echo Model not found. Training required.
    echo.
    echo Starting training...
    python train.py
    echo.
)

echo Starting web application...
python app.py
