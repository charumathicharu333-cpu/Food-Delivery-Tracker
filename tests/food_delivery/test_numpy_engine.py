
import numpy as np
import pandas as pd
import pytest

from src.food_delivery.numpy_engine import (
    load_settings,
    process_orders,
    validate_orders,
)


@pytest.fixture
def settings():
    return load_settings()


@pytest.fixture
def sample_orders():
    return pd.DataFrame({
        "order_id": [1001, 1002, 1003, 1004, 1005],
        "order_amount": [200.0, 500.0, 100.0, 300.0, 400.0],
        "delivery_time_minutes": [25, 70, 35, 45, 55],
        "rating": [5, 3, 4, 4, 5],
    })


def test_valid_orders(sample_orders):
    assert validate_orders(sample_orders).shape == (5, 4)


def test_empty_dataset_rejected():
    with pytest.raises(ValueError):
        validate_orders(pd.DataFrame())


def test_missing_column_rejected():
    data = pd.DataFrame({
        "order_id": [1],
        "order_amount": [100],
    })

    with pytest.raises(ValueError):
        validate_orders(data)


def test_negative_amount_rejected(sample_orders):
    sample_orders.loc[0, "order_amount"] = -10

    with pytest.raises(ValueError):
        validate_orders(sample_orders)


def test_invalid_rating_rejected(sample_orders):
    sample_orders.loc[0, "rating"] = 6

    with pytest.raises(ValueError):
        validate_orders(sample_orders)


def test_duplicate_order_id_rejected(sample_orders):
    sample_orders.loc[1, "order_id"] = 1001

    with pytest.raises(ValueError):
        validate_orders(sample_orders)


def test_missing_numeric_value_rejected(sample_orders):
    sample_orders.loc[0, "rating"] = np.nan

    with pytest.raises(ValueError):
        validate_orders(sample_orders)


def test_non_numeric_amount_rejected(sample_orders):
    sample_orders["order_amount"] = sample_orders[
        "order_amount"
    ].astype(object)
    sample_orders.loc[0, "order_amount"] = "invalid"

    with pytest.raises(ValueError):
        validate_orders(sample_orders)


def test_vectorized_delivery_fee(sample_orders, settings):
    result, _ = process_orders(sample_orders, settings)

    expected = np.clip(
        sample_orders["order_amount"].to_numpy() * 0.05,
        20,
        100,
    )

    np.testing.assert_allclose(
        result["delivery_fee"].to_numpy(),
        expected,
    )


def test_total_amount_calculation(sample_orders, settings):
    result, _ = process_orders(sample_orders, settings)

    expected = (
        result["order_amount"] + result["delivery_fee"]
    )

    np.testing.assert_allclose(
        result["total_amount"],
        expected,
    )


def test_matrix_transformation_shape(sample_orders, settings):
    result, report = process_orders(sample_orders, settings)

    assert report["matrix_shape"] == [5, 3]
    assert len(result) == 5


def test_performance_scores_are_valid(sample_orders, settings):
    result, _ = process_orders(sample_orders, settings)

    assert result["performance_score"].between(0, 100).all()


def test_on_time_calculation(sample_orders, settings):
    result, _ = process_orders(sample_orders, settings)

    assert result["on_time"].tolist() == [
        True, False, True, True, True
    ]


def test_three_dimensional_array(sample_orders, settings):
    _, report = process_orders(sample_orders, settings)

    assert report["three_dimensional_array_shape"] == [1, 5, 5]
    assert report["group_count"] == 1


def test_zero_amount_is_supported(sample_orders, settings):
    sample_orders.loc[0, "order_amount"] = 0

    result, _ = process_orders(sample_orders, settings)

    assert result.loc[0, "delivery_fee"] == 20


def test_non_dataframe_input_rejected():
    with pytest.raises(TypeError):
        validate_orders([1, 2, 3])


def test_infinite_amount_rejected(sample_orders):
    sample_orders.loc[0, "order_amount"] = np.inf

    with pytest.raises(ValueError):
        validate_orders(sample_orders)
