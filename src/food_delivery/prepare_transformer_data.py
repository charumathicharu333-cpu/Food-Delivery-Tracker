
"""Prepare a transparent 40,000-row dataset for Transformer processing."""

import json
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SETTINGS_PATH = (
    PROJECT_ROOT
    / "config"
    / "food_delivery"
    / "transformer_settings.json"
)


def load_settings():
    with SETTINGS_PATH.open("r", encoding="utf-8") as file:
        return json.load(file)


def prepare_data():
    settings = load_settings()

    data_settings = settings["data"]
    preparation = settings["preparation"]

    input_path = PROJECT_ROOT / data_settings["input_path"]
    output_path = PROJECT_ROOT / data_settings["prepared_input_path"]

    if not input_path.is_file():
        raise FileNotFoundError(f"Dataset not found: {input_path}")

    df = pd.read_csv(input_path)

    if df.empty:
        raise ValueError("Original dataset is empty")

    required = data_settings["required_columns"]
    missing_columns = set(required) - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {sorted(missing_columns)}"
        )

    original_count = len(df)

    if df["order_id"].duplicated().any():
        raise ValueError("Original order IDs must be unique")

    # Fill missing numerical values using original-data medians.
    for column in ["delivery_time_minutes", "rating"]:
        df[column] = pd.to_numeric(df[column], errors="coerce")

        if df[column].isna().all():
            raise ValueError(f"Cannot calculate median for {column}")

        median_value = df[column].median()
        df[column] = df[column].fillna(median_value)

    if (df["delivery_time_minutes"] < 0).any():
        raise ValueError("Delivery times cannot be negative")

    if not df["rating"].between(1, 5).all():
        raise ValueError("Ratings must be between 1 and 5")

    df["is_synthetic"] = False

    # Generate additional rows by deterministic sampling.
    additional_count = preparation["synthetic_records"]
    target_count = data_settings["target_records"]

    if original_count + additional_count != target_count:
        raise ValueError(
            "Original records plus synthetic records "
            "must equal target_records"
        )

    synthetic = df.sample(
        n=additional_count,
        replace=True,
        random_state=preparation["random_seed"],
    ).copy()

    # Assign new, unique order IDs.
    next_order_id = int(df["order_id"].max()) + 1

    synthetic["order_id"] = range(
        next_order_id,
        next_order_id + additional_count,
    )

    # Assign new customer IDs to synthetic orders.
    next_customer_id = int(df["customer_id"].max()) + 1

    synthetic["customer_id"] = range(
        next_customer_id,
        next_customer_id + additional_count,
    )

    synthetic["is_synthetic"] = True

    prepared = pd.concat(
        [df, synthetic],
        ignore_index=True,
    )

    if len(prepared) != target_count:
        raise RuntimeError("Prepared record count is incorrect")

    if prepared["order_id"].duplicated().any():
        raise RuntimeError("Duplicate order IDs found")

    if prepared.isna().any().any():
        raise RuntimeError("Missing values remain after preparation")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    prepared.to_csv(output_path, index=False)

    report = {
        "original_records": original_count,
        "synthetic_records_added": additional_count,
        "total_records": len(prepared),
        "missing_values_after_cleaning": int(
            prepared.isna().sum().sum()
        ),
        "duplicate_order_ids": int(
            prepared["order_id"].duplicated().sum()
        ),
        "synthetic_records_marked": int(
            prepared["is_synthetic"].sum()
        ),
        "output_file": str(output_path.relative_to(PROJECT_ROOT)),
    }

    report_path = (
        PROJECT_ROOT
        / "reports"
        / "food_delivery"
        / "transformer_preparation_report.json"
    )

    report_path.parent.mkdir(parents=True, exist_ok=True)

    with report_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print(json.dumps(report, indent=4))

    return report


if __name__ == "__main__":
    prepare_data()
