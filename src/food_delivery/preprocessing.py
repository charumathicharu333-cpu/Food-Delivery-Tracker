
import json
import time
from pathlib import Path

import pandas as pd
import psutil


ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "config" / "food_delivery" / "settings.json"

REQUIRED_COLUMNS = [
    "order_id",
    "customer_id",
    "restaurant",
    "city",
    "delivery_partner",
    "order_amount",
    "delivery_time_minutes",
    "rating",
    "order_status",
    "order_date",
]


def load_settings():
    if not CONFIG_PATH.exists():
        raise FileNotFoundError("Settings file not found")

    with open(CONFIG_PATH, "r", encoding="utf-8") as file:
        settings = json.load(file)

    for key in ["output_file", "cleaned_file", "report_file"]:
        if not isinstance(settings.get(key), str) or not settings[key].strip():
            raise ValueError(f"Invalid or missing setting: {key}")

    return settings


def run_pipeline():
    settings = load_settings()

    input_path = ROOT / settings["output_file"]
    output_path = ROOT / settings["cleaned_file"]
    report_path = ROOT / settings["report_file"]

    if not input_path.is_file():
        raise FileNotFoundError(f"Input CSV not found: {input_path}")

    process = psutil.Process()
    memory_before = process.memory_info().rss / (1024 * 1024)

    start_time = time.perf_counter()

    df = pd.read_csv(input_path)

    if df.empty:
        raise ValueError("Input CSV contains no records")

    missing_columns = [
        column for column in REQUIRED_COLUMNS
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    original_records = len(df)
    missing_before = int(df.isna().sum().sum())

    if df["order_id"].isna().any():
        raise ValueError("Order IDs cannot be missing")

    df = df.drop_duplicates(subset=["order_id"]).copy()

    numeric_columns = [
        "order_id",
        "customer_id",
        "order_amount",
        "delivery_time_minutes",
        "rating",
    ]

    for column in numeric_columns:
        df[column] = pd.to_numeric(df[column], errors="raise")

    if (df["order_amount"] <= 0).any():
        raise ValueError("Order amounts must be positive")

    if (df["customer_id"] <= 0).any():
        raise ValueError("Customer IDs must be positive")

    if not df["rating"].dropna().between(1, 5).all():
        raise ValueError("Ratings must be between 1 and 5")

    if not df["delivery_time_minutes"].dropna().between(1, 1440).all():
        raise ValueError("Delivery time must be between 1 and 1440 minutes")

    if not df["order_id"].is_unique:
        raise ValueError("Duplicate order IDs remain")

    for column in ["rating", "delivery_time_minutes"]:
        if df[column].isna().all():
            raise ValueError(f"Cannot impute entirely missing column: {column}")

        df[column] = df[column].fillna(df[column].median())

    missing_after = int(df.isna().sum().sum())

    if missing_after > 0:
        raise ValueError("Missing values remain after cleaning")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(output_path, index=False)

    elapsed = time.perf_counter() - start_time
    memory_after = process.memory_info().rss / (1024 * 1024)

    report = {
        "project": settings["project_name"],
        "input_records": original_records,
        "cleaned_records": len(df),
        "duplicate_records_removed": original_records - len(df),
        "missing_values_before": missing_before,
        "missing_values_after": missing_after,
        "execution_time_seconds": round(elapsed, 6),
        "records_per_second": round(len(df) / elapsed, 2),
        "memory_before_mb": round(memory_before, 2),
        "memory_after_mb": round(memory_after, 2),
        "memory_change_mb": round(memory_after - memory_before, 2),
        "output_file": str(output_path),
    }

    with open(report_path, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print("\nFOOD DELIVERY DATA CLEANING")
    print("--------------------------------")
    print(f"Original records    : {original_records}")
    print(f"Cleaned records     : {len(df)}")
    print(f"Duplicates removed  : {original_records - len(df)}")
    print(f"Missing before      : {missing_before}")
    print(f"Missing after       : {missing_after}")
    print(f"Execution time      : {elapsed:.4f} seconds")
    print(f"Records/second      : {len(df) / elapsed:.2f}")
    print(f"Memory change       : {memory_after - memory_before:.2f} MB")
    print(f"Cleaned CSV         : {output_path}")
    print(f"Report              : {report_path}")

    return report


if __name__ == "__main__":
    run_pipeline()
