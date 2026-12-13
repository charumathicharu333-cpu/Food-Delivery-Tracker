
"""Day 18 Task 2 visualization tests."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.food_delivery.day18_visualization import (
    validate_data,
    prepare_data,
    create_visualizations,
)


@pytest.fixture
def sample_data():
    return pd.DataFrame({
        "order_amount": [200, 400, 600, 800, 1000],
        "delivery_time_minutes": [20, 30, 40, 50, 60],
        "rating": [2, 3, 4, 5, 4]
    })


@pytest.fixture
def settings(tmp_path):
    return {
        "project_name": "Food Delivery Tracker",
        "output_directory": str(tmp_path / "charts"),
        "numeric_columns": [
            "order_amount",
            "delivery_time_minutes",
            "rating"
        ],
        "scatter_x": "delivery_time_minutes",
        "scatter_y": "order_amount",
        "distribution_columns": [
            "order_amount",
            "delivery_time_minutes"
        ],
        "figure_dpi": 80,
        "figure_width": 8,
        "figure_height": 5,
        "kde_enabled": True
    }


def test_valid_data(sample_data):
    assert validate_data(
        sample_data,
        ["order_amount", "delivery_time_minutes", "rating"]
    )


def test_empty_data_rejected():
    with pytest.raises(ValueError, match="empty"):
        validate_data(
            pd.DataFrame(),
            ["order_amount"]
        )


def test_one_record_rejected():
    data = pd.DataFrame({
        "order_amount": [200]
    })

    with pytest.raises(ValueError, match="two records"):
        validate_data(data, ["order_amount"])


def test_missing_column_rejected(sample_data):
    with pytest.raises(
        ValueError,
        match="Missing numeric column"
    ):
        validate_data(
            sample_data,
            ["invalid_column"]
        )


def test_missing_values_rejected(sample_data):
    sample_data["order_amount"] = (
        sample_data["order_amount"].astype(float)
    )

    sample_data.loc[0, "order_amount"] = np.nan

    with pytest.raises(
        ValueError,
        match="Missing values"
    ):
        validate_data(
            sample_data,
            ["order_amount"]
        )


def test_infinite_values_rejected(sample_data):
    sample_data["order_amount"] = (
        sample_data["order_amount"].astype(float)
    )

    sample_data.loc[0, "order_amount"] = np.inf

    with pytest.raises(
        ValueError,
        match="Infinite values"
    ):
        validate_data(
            sample_data,
            ["order_amount"]
        )


def test_negative_infinity_rejected(sample_data):
    sample_data["order_amount"] = (
        sample_data["order_amount"].astype(float)
    )

    sample_data.loc[0, "order_amount"] = -np.inf

    with pytest.raises(
        ValueError,
        match="Infinite values"
    ):
        validate_data(
            sample_data,
            ["order_amount"]
        )


def test_non_numeric_column_rejected():
    data = pd.DataFrame({
        "order_amount": ["one", "two"]
    })

    with pytest.raises(
        ValueError,match="must contain numeric values"    ):
        prepare_data(
            data,
            ["order_amount"]
        )


def test_constant_column_rejected():
    data = pd.DataFrame({
        "order_amount": [100, 100, 100]
    })

    with pytest.raises(
        ValueError,
        match="distinct values"
    ):
        validate_data(
            data,
            ["order_amount"]
        )


def test_empty_numeric_columns_rejected(sample_data):
    with pytest.raises(
        ValueError,
        match="cannot be empty"
    ):
        validate_data(
            sample_data,
            []
        )


def test_median_missing_value_imputation():
    data = pd.DataFrame({
        "order_amount": [100.0, np.nan, 300.0],
        "delivery_time_minutes": [20.0, 30.0, 40.0]
    })

    prepared, report = prepare_data(
        data,
        ["order_amount", "delivery_time_minutes"]
    )

    assert prepared["order_amount"].isna().sum() == 0
    assert prepared.loc[1, "order_amount"] == 200.0
    assert report["order_amount"]["missing_values_filled"] == 1


def test_all_missing_numeric_column_rejected():
    data = pd.DataFrame({
        "order_amount": [np.nan, np.nan]
    })

    with pytest.raises(
        ValueError,
        match="no valid numeric values"
    ):
        prepare_data(
            data,
            ["order_amount"]
        )


def test_four_charts_generated(sample_data, settings):
    result = create_visualizations(
        sample_data,
        settings
    )

    assert len(result["charts"]) == 4

    output_dir = Path(settings["output_directory"])

    for filename in result["charts"]:
        chart_path = output_dir / filename

        assert chart_path.is_file()
        assert chart_path.stat().st_size > 0


def test_invalid_scatter_columns_rejected(
    sample_data,
    settings
):
    settings["scatter_x"] = "invalid_column"

    with pytest.raises(
        ValueError,
        match="Scatter plot columns"
    ):
        create_visualizations(
            sample_data,
            settings
        )


def test_same_scatter_columns_rejected(
    sample_data,
    settings
):
    settings["scatter_y"] = settings["scatter_x"]

    with pytest.raises(
        ValueError,
        match="two different columns"
    ):
        create_visualizations(
            sample_data,
            settings
        )


def test_invalid_distribution_column_rejected(
    sample_data,
    settings
):
    settings["distribution_columns"] = [
        "invalid_column"
    ]

    with pytest.raises(
        ValueError,
        match="Invalid distribution"
    ):
        create_visualizations(
            sample_data,
            settings
        )


def test_invalid_figure_size_rejected(
    sample_data,
    settings
):
    settings["figure_dpi"] = 0

    with pytest.raises(
        ValueError,
        match="positive"
    ):
        create_visualizations(
            sample_data,
            settings
        )


def test_original_data_not_modified():
    data = pd.DataFrame({
        "order_amount": [100.0, np.nan, 300.0]
    })

    original = data.copy(deep=True)

    prepare_data(
        data,
        ["order_amount"]
    )

    pd.testing.assert_frame_equal(data, original)


def test_non_dataframe_rejected():
    with pytest.raises(TypeError):
        validate_data(
            [100, 200, 300],
            ["order_amount"]
        )
