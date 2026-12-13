
"""NumPy vector calculations for the Food Delivery Tracker."""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "config/food_delivery/numpy_settings.json"
DEFAULT_INPUT = ROOT / "data/food_delivery/cleaned_orders.csv"

def load_settings(config_path=DEFAULT_CONFIG):
    """Load and validate external NumPy settings."""
    config_path = Path(config_path)

    if not config_path.is_file():
        raise FileNotFoundError(f"Settings file not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as file:
        settings = json.load(file)

    required = [
        "target_records",
        "delivery_fee_rate",
        "minimum_delivery_fee",
        "maximum_delivery_fee",
        "delivery_time_limit_minutes",
        "rating_max",
        "matrix_weights",
        "matrix_transform",
        "records_per_group",
        "output_report",
        "currency",
    ]

    missing = [key for key in required if key not in settings]
    if missing:
        raise ValueError(f"Missing settings: {missing}")

    if settings["target_records"] <= 0:
        raise ValueError("target_records must be positive")

    if settings["records_per_group"] <= 0:
        raise ValueError("records_per_group must be positive")

    if settings["minimum_delivery_fee"] < 0:
        raise ValueError("Minimum delivery fee cannot be negative")

    if settings["maximum_delivery_fee"] < settings["minimum_delivery_fee"]:
        raise ValueError("Maximum fee must be >= minimum fee")

    weights = np.asarray(settings["matrix_weights"], dtype=float)
    matrix = np.asarray(settings["matrix_transform"], dtype=float)

    if weights.shape != (3,) or not np.isfinite(weights).all():
        raise ValueError("matrix_weights must contain 3 finite numbers")

    if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
        raise ValueError("matrix_transform must be a finite 3x3 matrix")

    if not np.isfinite(settings["delivery_fee_rate"]):
        raise ValueError("Delivery fee rate must be finite")

    if settings["delivery_fee_rate"] < 0:
        raise ValueError("Delivery fee rate cannot be negative")

    if settings["delivery_time_limit_minutes"] <= 0:
        raise ValueError("Delivery time limit must be positive")

    if settings["rating_max"] <= 0:
        raise ValueError("rating_max must be positive")

    return settings


def validate_orders(data):
    """Validate order data before numerical processing."""
    if not isinstance(data, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame")

    if data.empty:
        raise ValueError("Order dataset cannot be empty")

    required = [
        "order_id",
        "order_amount",
        "delivery_time_minutes",
        "rating",
    ]

    missing = [column for column in required if column not in data.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    if data["order_id"].isna().any():
        raise ValueError("Order IDs cannot be missing")

    if data["order_id"].duplicated().any():
        raise ValueError("Duplicate order IDs are not allowed")

    for column in ["order_amount", "delivery_time_minutes", "rating"]:
        try:
            values = pd.to_numeric(data[column], errors="raise").to_numpy(
                dtype=np.float64
            )
        except (ValueError, TypeError) as exc:
            raise ValueError(f"{column} must contain numeric values") from exc

        if not np.isfinite(values).all():
            raise ValueError(f"{column} contains missing or non-finite values")

    if (data["order_amount"].to_numpy(dtype=float) < 0).any():
        raise ValueError("Order amounts cannot be negative")

    if (data["delivery_time_minutes"].to_numpy(dtype=float) < 0).any():
        raise ValueError("Delivery times cannot be negative")

    ratings = data["rating"].to_numpy(dtype=float)
    if ((ratings < 0) | (ratings > 5)).any():
        raise ValueError("Ratings must be between 0 and 5")

    return data


def process_orders(data, settings):
    """Perform vectorized calculations and matrix operations."""
    validate_orders(data)

    started = time.perf_counter()

    amount = data["order_amount"].to_numpy(dtype=np.float64)
    delivery_time = data["delivery_time_minutes"].to_numpy(
        dtype=np.float64
    )
    rating = data["rating"].to_numpy(dtype=np.float64)

    # 1. Vectorized delivery fee calculation.
    delivery_fee = np.clip(
        amount * settings["delivery_fee_rate"],
        settings["minimum_delivery_fee"],
        settings["maximum_delivery_fee"],
    )

    total_amount = amount + delivery_fee

    # 2. Create a three-feature NumPy matrix.
    features = np.column_stack(
        (amount, delivery_time, rating)
    )

    # Normalize features to a common scale.
    scale = np.array(
        [
            max(float(np.max(amount)), 1.0),
            max(float(settings["delivery_time_limit_minutes"]), 1.0),
            float(settings["rating_max"]),
        ]
    )

    normalized = features / scale

    # 3. Linear algebra matrix transformation.
    transformation = np.asarray(
        settings["matrix_transform"], dtype=np.float64
    )

    transformed = normalized @ transformation

    # 4. Dot product: weighted delivery performance score.
    weights = np.asarray(
        settings["matrix_weights"], dtype=np.float64
    )

    performance_score = np.dot(transformed, weights) * 100

    performance_score = np.clip(performance_score, 0, 100)

    # 5. Three-dimensional array operations.
    # Each group contains five orders and five numerical features.
    group_size = int(settings["records_per_group"])

    three_d_features = np.column_stack(
        (
            amount,
            delivery_time,
            rating,
            delivery_fee,
            performance_score,
        )
    )

    usable_count = (
        len(three_d_features) // group_size
    ) * group_size

    grouped = three_d_features[:usable_count].reshape(
        -1, group_size, 5
    )

    group_averages = grouped.mean(axis=1)

    # Create output DataFrame without modifying original input.
    result = data.copy()
    result["delivery_fee"] = np.round(delivery_fee, 2)
    result["total_amount"] = np.round(total_amount, 2)
    result["performance_score"] = np.round(
        performance_score, 2
    )
    result["on_time"] = (
        delivery_time <= settings["delivery_time_limit_minutes"]
    )

    elapsed = time.perf_counter() - started

    report = {
        "project": "Food Delivery Tracker",
        "task": "Day 17 - NumPy Vector Calculations",
        "records_processed": int(len(data)),
        "processing_time_seconds": round(elapsed, 6),
        "records_per_second": round(
            len(data) / elapsed if elapsed > 0 else 0, 2
        ),
        "numpy_version": np.__version__,
        "matrix_shape": list(transformed.shape),
        "three_dimensional_array_shape": list(grouped.shape),
        "group_count": int(len(grouped)),
        "average_delivery_fee": round(
            float(delivery_fee.mean()), 2
        ),
        "average_total_amount": round(
            float(total_amount.mean()), 2
        ),
        "average_performance_score": round(
            float(performance_score.mean()), 2
        ),
        "on_time_orders": int(result["on_time"].sum()),
        "late_orders": int((~result["on_time"]).sum()),
        "group_average_shape": list(group_averages.shape),
        "currency": settings["currency"],
    }

    return result, report


def run_pipeline(
    input_path=DEFAULT_INPUT,
    config_path=DEFAULT_CONFIG,
):
    """Load data, process orders and save the performance report."""
    input_path = Path(input_path)

    if not input_path.is_file():
        raise FileNotFoundError(f"Input CSV not found: {input_path}")

    settings = load_settings(config_path)
    data = pd.read_csv(input_path)

    if len(data) != settings["target_records"]:
        raise ValueError(
            f"Expected {settings['target_records']} records, "
            f"received {len(data)}"
        )

    result, report = process_orders(data, settings)

    report_path = ROOT / settings["output_report"]
    report_path.parent.mkdir(parents=True, exist_ok=True)

    result_path = ROOT / "data/food_delivery/numpy_orders.csv"
    result.to_csv(result_path, index=False)

    with report_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print("\n===== NUMPY FOOD DELIVERY REPORT =====")
    for key, value in report.items():
        print(f"{key}: {value}")

    print(f"\nOutput saved: {result_path}")
    print(f"Report saved: {report_path}")

    return result, report


if __name__ == "__main__":
    run_pipeline()
