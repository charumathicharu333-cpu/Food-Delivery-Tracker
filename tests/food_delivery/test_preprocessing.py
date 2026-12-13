
"""Tests for Day 18 Food Delivery Tracker preprocessing."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.food_delivery.day18_preprocessing import (
    load_settings,
    validate_data,
    split_data,
    preprocess,
)


ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def settings():
    return {
        "numeric_columns": [
            "order_amount",
            "delivery_time_minutes",
            "rating",
        ],
        "categorical_columns": [
            "restaurant",
            "city",
            "delivery_partner",
            "order_status",
        ],
        "test_size": 0.2,
        "random_seed": 42,
        "outlier_iqr_multiplier": 1.5,
    }


@pytest.fixture
def sample_data():
    return pd.DataFrame({
        "order_id": range(1, 11),
        "order_date": ["2026-12-01"] * 10,
        "customer_id": range(101, 111),
        "order_amount": [
            100, 120, 150, 180, 200,
            220, 250, 280, 300, 350
        ],
        "delivery_time_minutes": [
            20, 25, 30, 35, 40,
            45, 50, 55, 60, 65
        ],
        "rating": [3, 4, 5, 4, 3, 5, 4, 3, 5, 4],
        "restaurant": ["A", "B"] * 5,
        "city": ["Coimbatore", "Chennai"] * 5,
        "delivery_partner": ["P1", "P2"] * 5,
        "order_status": ["Delivered", "Pending"] * 5,
    })


def test_load_settings():
    config = load_settings()

    settings_path = (
        ROOT
        / "config"
        / "food_delivery"
        / "preprocessing_settings.json"
    )

    with open(settings_path, encoding="utf-8") as file:
        expected_settings = json.load(file)

    assert config["target_records"] == expected_settings["target_records"]
    assert config["target_records"] == 35000
    assert config["test_size"] == 0.2
    assert config["random_seed"] == 42


def test_valid_data(sample_data, settings):
    assert validate_data(sample_data, settings) is not None


def test_empty_data_rejected(sample_data, settings):
    with pytest.raises(ValueError, match="empty"):
        validate_data(sample_data.iloc[0:0], settings)


def test_missing_column_rejected(sample_data, settings):
    sample_data = sample_data.drop(columns=["rating"])

    with pytest.raises(ValueError, match="Missing required columns"):
        validate_data(sample_data, settings)


def test_duplicate_order_id_rejected(sample_data, settings):
    sample_data.loc[1, "order_id"] = sample_data.loc[0, "order_id"]

    with pytest.raises(ValueError, match="unique"):
        validate_data(sample_data, settings)


def test_infinite_numeric_value_is_rejected(sample_data, settings):
    sample_data["order_amount"] = sample_data["order_amount"].astype(float)
    sample_data.loc[0, "order_amount"] = np.inf

    with pytest.raises(ValueError, match="infinite"):
        validate_data(sample_data, settings)


def test_negative_order_amount_rejected(sample_data, settings):
    sample_data.loc[0, "order_amount"] = -10

    with pytest.raises(ValueError, match="negative"):
        validate_data(sample_data, settings)


def test_invalid_rating_rejected(sample_data, settings):
    sample_data.loc[0, "rating"] = 6

    with pytest.raises(ValueError, match="rating"):
        validate_data(sample_data, settings)


def test_split_data_sizes(sample_data):
    train, test = split_data(sample_data, 0.2, 42)

    assert len(train) == 8
    assert len(test) == 2


def test_split_data_rejects_one_record(sample_data):
    with pytest.raises(ValueError, match="At least two"):
        split_data(sample_data.iloc[:1], 0.2, 42)


def test_preprocessing_removes_missing_values(sample_data, settings):
    train = sample_data.iloc[:8].copy()
    test = sample_data.iloc[8:].copy()

    train.loc[0, "order_amount"] = np.nan
    test.loc[8, "rating"] = np.nan
    train.loc[1, "restaurant"] = None

    train_out, test_out, _ = preprocess(train, test, settings)

    assert train_out.isna().sum().sum() == 0
    assert test_out.isna().sum().sum() == 0


def test_preprocessing_one_hot_encodes_categories(sample_data, settings):
    train = sample_data.iloc[:8].copy()
    test = sample_data.iloc[8:].copy()

    train_out, test_out, _ = preprocess(train, test, settings)

    assert "restaurant_A" in train_out.columns
    assert "restaurant_B" in train_out.columns
    assert list(train_out.columns) == list(test_out.columns)


def test_preprocessing_preserves_metadata(sample_data, settings):
    train = sample_data.iloc[:8].copy()
    test = sample_data.iloc[8:].copy()

    train_out, test_out, _ = preprocess(train, test, settings)

    for column in ["order_id", "order_date", "customer_id"]:
        assert column in train_out.columns
        assert column in test_out.columns


def test_all_missing_numeric_column_rejected(sample_data, settings):
    train = sample_data.iloc[:8].copy()
    test = sample_data.iloc[8:].copy()

    train["order_amount"] = np.nan

    with pytest.raises(ValueError, match="no usable training values"):
        preprocess(train, test, settings)


def test_all_missing_categorical_column_rejected(sample_data, settings):
    train = sample_data.iloc[:8].copy()
    test = sample_data.iloc[8:].copy()

    train["restaurant"] = None

    with pytest.raises(ValueError, match="no usable training values"):
        preprocess(train, test, settings)
