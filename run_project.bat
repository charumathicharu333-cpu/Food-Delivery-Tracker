
@echo off
setlocal

echo =====================================
echo     FOOD DELIVERY TRACKER
echo =====================================

echo.
echo [1/3] Generating 25,000 records...
python -m src.food_delivery.generate_data

if errorlevel 1 goto error

echo.
echo [2/3] Cleaning food delivery data...
python -m src.food_delivery.preprocessing

if errorlevel 1 goto error

echo.
echo [3/3] Running automated tests...
python -m pytest tests\food_delivery -v

if errorlevel 1 goto error

echo.
echo =====================================
echo       PROJECT COMPLETED
echo =====================================
exit /b 0

:error
echo.
echo PROJECT FAILED. Check the error above.
exit /b 1
