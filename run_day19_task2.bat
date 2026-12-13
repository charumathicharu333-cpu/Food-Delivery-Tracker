
@echo off
title Day 19 Task 2 - Sentiment Classification

cd /d "%~dp0"

echo ============================================================
echo DAY 19 TASK 2 - SENTIMENT CLASSIFICATION
echo ============================================================

echo.
echo [1/3] Running sentiment classification...

python -m src.food_delivery.sentiment

if errorlevel 1 (
    echo.
    echo ERROR: Sentiment classification failed.
    pause
    exit /b 1
)

echo.
echo [2/3] Running sentiment tests...

python -m pytest tests/food_delivery/test_sentiment.py -v

if errorlevel 1 (
    echo.
    echo ERROR: Sentiment tests failed.
    pause
    exit /b 1
)

echo.
echo [3/3] DAY 19 TASK 2 COMPLETED SUCCESSFULLY!

echo.
echo Model: models\sentiment_model.joblib
echo Report: reports\food_delivery\sentiment_report.json

pause
