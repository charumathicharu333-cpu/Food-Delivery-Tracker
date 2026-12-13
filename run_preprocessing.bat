@echo off
setlocal

cd /d "%~dp0"

echo FOOD DELIVERY TRACKER - DAY 18
echo -------------------------------

python -m src.food_delivery.day18_preprocessing

if errorlevel 1 (
    echo Preprocessing failed.
    exit /b 1
)

echo.
echo Day 18 preprocessing completed successfully.
exit /b 0