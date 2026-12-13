# Security note:
# Python random is used only for reproducible synthetic
# dataset generation. It is not used for passwords,
# tokens, authentication, or cryptographic operations.
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "config" / "food_delivery" / "settings.json"


def load_settings():
    if not CONFIG_PATH.exists():
        raise FileNotFoundError(f"Settings not found: {CONFIG_PATH}")

    with open(CONFIG_PATH, "r", encoding="utf-8") as file:
        settings = json.load(file)

    count = settings.get("target_records")

    if not isinstance(count, int) or isinstance(count, bool) or count <= 0:
        raise ValueError("target_records must be a positive integer")

    return settings


def generate_data():
    settings = load_settings()
    count = settings["target_records"]
    seed = settings["random_seed"]

    random.seed(seed)
    np.random.seed(seed)

    restaurants = [
        "Annapoorna", "A2B", "Dominos", "Pizza Hut",
        "Burger King", "KFC", "Subway", "Saravana Bhavan",
        "Sree Anandhaas", "Dindigul Thalappakatti"
    ]

    cities = [
        "Coimbatore", "Chennai", "Bangalore",
        "Erode", "Salem", "Tiruppur", "Madurai"
    ]

    statuses = [
        "Delivered", "Cancelled", "Pending",
        "Preparing", "Out for Delivery"
    ]

    partners = [
        "Partner_A", "Partner_B", "Partner_C",
        "Partner_D", "Partner_E"
    ]

    start = time.perf_counter()

    df = pd.DataFrame({
        "order_id": range(100001, 100001 + count),
        "customer_id": np.random.randint(1000, 10000, count),
        "restaurant": random.choices(restaurants, k=count),
        "city": random.choices(cities, k=count),
        "delivery_partner": random.choices(partners, k=count),
        "order_amount": np.random.randint(100, 2001, count),
        "delivery_time_minutes": np.random.randint(10, 91, count),
        "rating": np.random.randint(1, 6, count),
        "order_status": random.choices(statuses, k=count),
        "order_date": pd.date_range(
            start="2026-01-01", periods=count, freq="min"
        ).astype(str)
    })

    missing_percentage = settings.get("missing_value_percentage", 2)

    if (
        not isinstance(missing_percentage, (int, float))
        or isinstance(missing_percentage, bool)
        or not 0 <= missing_percentage <= 100
    ):
        raise ValueError("missing_value_percentage must be between 0 and 100")

    missing_count = int(count * missing_percentage / 100)

    for column in ["rating", "delivery_time_minutes"]:
        if missing_count:
            indexes = np.random.choice(
                count, size=missing_count, replace=False
            )
            df.loc[indexes, column] = np.nan

    output = ROOT / settings["output_file"]
    output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output, index=False)

    elapsed = time.perf_counter() - start

    print("\nFOOD DELIVERY DATA GENERATION")
    print("--------------------------------")
    print(f"Records generated : {len(df)}")
    print(f"Missing values    : {int(df.isna().sum().sum())}")
    print(f"Output file       : {output}")
    print(f"Execution time    : {elapsed:.4f} seconds")
    print(f"Records/second    : {len(df) / elapsed:.2f}")

    return df


if __name__ == "__main__":
    generate_data()
