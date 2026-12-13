
@echo off
setlocal

echo ========================================
echo FOOD DELIVERY TRACKER - DAY 17 TASK 2
echo ========================================

python -m src.food_delivery.numpy_engine

if errorlevel 1 (
    echo ERROR: NumPy pipeline failed.
    exit /b 1
)

echo.
echo NumPy processing completed successfully.
exit /b 0
