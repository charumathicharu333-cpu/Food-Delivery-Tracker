
@echo off
title Food Delivery Tracker - Day 19 Regression

cd /d E:\Food-Delivery-Tracker

echo ==========================================
echo FOOD DELIVERY TRACKER - DAY 19
echo SCikit-Learn Linear Regression
echo ==========================================

echo.
echo [1/3] Generating food delivery data...
python -m src.food_delivery.generate_data
if errorlevel 1 goto error

echo.
echo [2/3] Preprocessing food delivery data...
python -m src.food_delivery.preprocessing
if errorlevel 1 goto error

echo.
echo [3/3] Training regression model...
python -m src.food_delivery.regression
if errorlevel 1 goto error

echo.
echo ==========================================
echo DAY 19 WORKFLOW COMPLETED SUCCESSFULLY
echo ==========================================
pause
exit /b 0

:error
echo.
echo ERROR: Workflow failed. Check the output above.
pause
exit /b 1
