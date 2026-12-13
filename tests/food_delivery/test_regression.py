
import json

import joblib
import numpy as np
import pandas as pd
import pytest

from src.food_delivery.regression import run_regression


@pytest.fixture
def regression_files(tmp_path):
    """Create a temporary dataset and regression configuration."""
    data_dir = tmp_path / "data"
    data_dir.mkdir()

    input_file = data_dir / "orders.csv"

    df = pd.DataFrame({
        "delivery_time_minutes": np.arange(10, 50),
        "rating": [1, 2, 3, 4, 5] * 8,
        "restaurant": ["A", "B"] * 20,
        "city": ["Coimbatore", "Chennai"] * 20,
        "delivery_partner": ["P1", "P2", "P3", "P4"] * 10,
        "order_status": ["Delivered", "Completed"] * 20,
        "order_amount": np.arange(100, 500, 10),
    })

    df.to_csv(input_file, index=False)

    config = {
        "project_name": "Food Delivery Tracker",
        "target_records": 40,
        "random_seed": 42,
        "test_size": 0.2,
        "input_file": str(input_file),
        "report_file": str(tmp_path / "reports" / "report.json"),
        "model_file": str(tmp_path / "models" / "model.joblib"),
        "target_column": "order_amount",
        "numeric_features": [
            "delivery_time_minutes",
            "rating"
        ],
        "categorical_features": [
            "restaurant",
            "city",
            "delivery_partner",
            "order_status"
        ],
        "currency": "INR"
    }

    config_file = tmp_path / "settings.json"
    config_file.write_text(json.dumps(config), encoding="utf-8")

    return {
        "directory": tmp_path,
        "input": input_file,
        "config": config_file,
        "settings": config,
    }


def test_regression_trains_and_saves_model(regression_files):
    report = run_regression(regression_files["config"])

    assert report["total_records"] == 40
    assert report["training_records"] == 32
    assert report["testing_records"] == 8

    assert report["model"] == "Linear Regression"
    assert report["metrics"]["rmse"] >= 0
    assert report["metrics"]["mae"] >= 0
    assert np.isfinite(report["metrics"]["r2_score"])

    assert (
        regression_files["directory"]
        / "models" / "model.joblib"
    ).exists()

    assert (
        regression_files["directory"]
        / "reports" / "report.json"
    ).exists()


def test_saved_model_can_be_loaded(regression_files):
    run_regression(regression_files["config"])

    model_path = (
        regression_files["directory"]
        / "models" / "model.joblib"
    )

    model = joblib.load(model_path)

    sample = pd.DataFrame({
        "delivery_time_minutes": [25],
        "rating": [4],
        "restaurant": ["A"],
        "city": ["Coimbatore"],
        "delivery_partner": ["P1"],
        "order_status": ["Delivered"],
    })

    prediction = model.predict(sample)

    assert len(prediction) == 1
    assert np.isfinite(prediction[0])


def test_missing_input_file_raises_error(regression_files):
    settings = regression_files["settings"].copy()
    settings["input_file"] = str(
        regression_files["directory"] / "missing.csv"
    )

    config_file = regression_files["config"]
    config_file.write_text(json.dumps(settings), encoding="utf-8")

    with pytest.raises(FileNotFoundError, match="Input dataset not found"):
        run_regression(config_file)


def test_missing_feature_column_raises_error(regression_files):
    df = pd.read_csv(regression_files["input"])
    df = df.drop(columns=["rating"])
    df.to_csv(regression_files["input"], index=False)

    with pytest.raises(ValueError, match="Missing required columns"):
        run_regression(regression_files["config"])


def test_non_numeric_target_raises_error(regression_files):
    df = pd.read_csv(regression_files["input"])
    df["order_amount"] = "invalid"
    df.to_csv(regression_files["input"], index=False)

    with pytest.raises(ValueError, match="Target column contains"):
        run_regression(regression_files["config"])


def test_dataset_with_too_few_records_raises_error(regression_files):
    df = pd.read_csv(regression_files["input"])
    df.head(5).to_csv(regression_files["input"], index=False)

    with pytest.raises(ValueError, match="At least 10 records"):
        run_regression(regression_files["config"])


def test_invalid_test_size_raises_error(regression_files):
    settings = regression_files["settings"].copy()
    settings["test_size"] = 0.05

    config_file = regression_files["config"]
    config_file.write_text(json.dumps(settings), encoding="utf-8")

    with pytest.raises(ValueError, match="test_size must be between"):
        run_regression(config_file)


def test_empty_dataset_raises_error(regression_files):
    pd.DataFrame().to_csv(regression_files["input"], index=False)

    with pytest.raises(ValueError, match="Dataset is empty"):
        run_regression(regression_files["config"])
