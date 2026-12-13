@echo off
cd /d "%~dp0"

echo Running Day 18 Task 2 - Data Visualization
python -m src.food_delivery.day18_visualization

if errorlevel 1 (
    echo Visualization failed.
    exit /b 1
)

echo Visualization completed successfully.