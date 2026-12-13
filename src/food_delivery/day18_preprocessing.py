
"""Pandas preprocessing pipeline for Food Delivery Tracker."""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "config/food_delivery/preprocessing_settings.json"

REQUIRED_METADATA = ["order_id", "customer_id", "order_date"]


def load_settings():
    """Load and validate preprocessing configuration."""
    if not CONFIG_PATH.exists():
        raise FileNotFoundError(f"Configuration not found: {CONFIG_PATH}")

    with CONFIG_PATH.open("r", encoding="utf-8") as file:
        settings = json.load(file)

    test_size = settings.get("test_size")
    if (
        not isinstance(test_size, (int, float))
        or isinstance(test_size, bool)
        or not 0 < test_size < 1
    ):
        raise ValueError("test_size must be between 0 and 1")

    target = settings.get("target_records")
    if not isinstance(target, int) or isinstance(target, bool) or target <= 0:
        raise ValueError("target_records must be a positive integer")

    multiplier = settings.get("outlier_iqr_multiplier")
    if (
        not isinstance(multiplier, (int, float))
        or isinstance(multiplier, bool)
        or not np.isfinite(multiplier)
        or multiplier <= 0
    ):
        raise ValueError("outlier_iqr_multiplier must be positive")

    if settings.get("missing_value_strategy") != "median_mode":
        raise ValueError("Unsupported missing-value strategy")

    if settings.get("outlier_strategy") != "iqr_clip":
        raise ValueError("Unsupported outlier strategy")

    if settings.get("encoding_strategy") != "one_hot":
        raise ValueError("Unsupported encoding strategy")

    if settings.get("scaling_strategy") != "standard":
        raise ValueError("Unsupported scaling strategy")

    return settings


def validate_data(df, settings):
    """Validate input columns and values."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame")

    numeric = settings["numeric_columns"]
    categorical = settings["categorical_columns"]
    required = REQUIRED_METADATA + numeric + categorical

    if df.empty:
        raise ValueError("Input dataset cannot be empty")

    if df.columns.duplicated().any():
        raise ValueError("Duplicate column names are not allowed")

    missing_columns = sorted(set(required) - set(df.columns))
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    if df["order_id"].isna().any() or df["order_id"].duplicated().any():
        raise ValueError("order_id must be present and unique")

    if df[REQUIRED_METADATA].isna().any().any():
        raise ValueError("Metadata columns cannot contain missing values")

    for column in numeric:
        converted = pd.to_numeric(df[column], errors="coerce")
        values = converted.dropna().to_numpy(dtype=float)

        if not np.isfinite(values).all():
            raise ValueError(f"{column} contains infinite values")

        df[column] = converted

    for column in ["order_amount", "delivery_time_minutes"]:
        if (df[column].dropna() < 0).any():
            raise ValueError(f"{column} cannot contain negative values")

    if ((df["rating"].dropna() < 1) | (df["rating"].dropna() > 5)).any():
        raise ValueError("rating must be between 1 and 5")

    for column in categorical:
        non_missing = df[column].dropna()
        if not non_missing.map(lambda value: isinstance(value, str)).all():
            raise ValueError(f"{column} must contain text values")

    return df



def split_data(df, test_size, seed):
    """Create a reproducible random train/test split."""

    if len(df) < 2:
        raise ValueError("At least two records are required for splitting")

    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1")

    test_count = int(np.ceil(len(df) * test_size))
    test_count = max(1, min(test_count, len(df) - 1))

    rng = np.random.default_rng(seed)
    indexes = rng.permutation(len(df))

    test_indexes = indexes[:test_count]
    train_indexes = indexes[test_count:]

    train = df.iloc[train_indexes].copy()
    test = df.iloc[test_indexes].copy()

    return train, test
    """Create a reproducible random train/test split."""
    rng = np.random.default_rng(seed)
    indexes = rng.permutation(len(df))

    test_count = int(np.ceil(len(df) * test_size))
    test_indexes = indexes[:test_count]
    train_indexes = indexes[test_count:]

    train = df.iloc[train_indexes].copy()
    test = df.iloc[test_indexes].copy()

    return train, test


def preprocess(train, test, settings):
    """Fit transformations on training data and apply to test data."""
    numeric = settings["numeric_columns"]
    categorical = settings["categorical_columns"]
    multiplier = settings["outlier_iqr_multiplier"]

    train_features = train[REQUIRED_METADATA].copy()
    test_features = test[REQUIRED_METADATA].copy()

    missing_before = int(
        train[numeric + categorical].isna().sum().sum()
        + test[numeric + categorical].isna().sum().sum()
    )

    outlier_counts = {}
    scaling_parameters = {}

    # Numeric missing-value imputation and IQR clipping.
    for column in numeric:
        median = train[column].median()

        if pd.isna(median):
            raise ValueError(f"{column} contains no usable training values")

        train_values = train[column].fillna(median)
        test_values = test[column].fillna(median)

        q1 = train_values.quantile(0.25)
        q3 = train_values.quantile(0.75)
        iqr = q3 - q1

        lower = q1 - multiplier * iqr
        upper = q3 + multiplier * iqr

        outlier_counts[column] = int(
            ((train_values < lower) | (train_values > upper)).sum()
            + ((test_values < lower) | (test_values > upper)).sum()
        )

        train_values = train_values.clip(lower, upper)
        test_values = test_values.clip(lower, upper)

        mean = float(train_values.mean())
        std = float(train_values.std(ddof=0))

        if not np.isfinite(std) or std == 0:
            std = 1.0

        train_features[column] = (train_values - mean) / std
        test_features[column] = (test_values - mean) / std

        scaling_parameters[column] = {
            "mean": mean,
            "standard_deviation": std
        }

    # Categorical imputation and one-hot encoding.
    for column in categorical:
        modes = train[column].dropna().mode()

        if modes.empty:
            raise ValueError(f"{column} contains no usable training values")

        fill_value = modes.iloc[0]

        train_values = train[column].fillna(fill_value).astype(str)
        test_values = test[column].fillna(fill_value).astype(str)

        train_encoded = pd.get_dummies(
            train_values, prefix=column, dtype=int
        )
        test_encoded = pd.get_dummies(
            test_values, prefix=column, dtype=int
        )

        test_encoded = test_encoded.reindex(
            columns=train_encoded.columns,
            fill_value=0
        )

        train_features = pd.concat(
            [train_features, train_encoded], axis=1
        )
        test_features = pd.concat(
            [test_features, test_encoded], axis=1
        )

    # Confirm that preprocessing removed all feature missing values.
    feature_columns = numeric + [
        column
        for column in train_features.columns
        if any(column.startswith(f"{category}_") for category in categorical)
    ]

    if train_features[feature_columns].isna().any().any():
        raise ValueError("Missing values remain in training features")

    if test_features[feature_columns].isna().any().any():
        raise ValueError("Missing values remain in test features")

    if not np.isfinite(
        train_features[feature_columns].to_numpy(dtype=float)
    ).all():
        raise ValueError("Non-finite training features detected")

    if not np.isfinite(
        test_features[feature_columns].to_numpy(dtype=float)
    ).all():
        raise ValueError("Non-finite test features detected")

    details = {
        "missing_values_before": missing_before,
        "missing_values_after": 0,
        "outliers_clipped": outlier_counts,
        "scaling_parameters": scaling_parameters,
        "encoded_feature_count": len(feature_columns)
    }

    return train_features, test_features, details


def run_preprocessing():
    """Run the complete preprocessing pipeline."""
    start = time.perf_counter()

    settings = load_settings()

    input_path = ROOT / settings["input_file"]
    train_path = ROOT / settings["train_file"]
    test_path = ROOT / settings["test_file"]
    report_path = ROOT / settings["report_file"]

    if not input_path.exists():
        raise FileNotFoundError(f"Input dataset not found: {input_path}")

    df = pd.read_csv(input_path)

    if len(df) != settings["target_records"]:
        raise ValueError(
            f"Expected {settings['target_records']} records, "
            f"found {len(df)}"
        )

    df = validate_data(df, settings)

    train_raw, test_raw = split_data(
        df,
        settings["test_size"],
        settings["random_seed"]
    )

    train, test, details = preprocess(
        train_raw, test_raw, settings
    )

    train_path.parent.mkdir(parents=True, exist_ok=True)
    test_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    train.to_csv(train_path, index=False)
    test.to_csv(test_path, index=False)

    elapsed = time.perf_counter() - start
    total_records = len(df)

    report = {
        "project_name": settings["project_name"],
        "records_processed": total_records,
        "training_records": len(train),
        "testing_records": len(test),
        "train_test_ratio": settings["test_size"],
        "input_shape": list(df.shape),
        "train_shape": list(train.shape),
        "test_shape": list(test.shape),
        **details,
        "processing_time_seconds": elapsed,
        "records_per_second": total_records / elapsed,
        "pandas_version": pd.__version__,
        "output_files": {
            "train": settings["train_file"],
            "test": settings["test_file"]
        }
    }

    with report_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print("\nFOOD DELIVERY PANDAS PREPROCESSING")
    print("-----------------------------------")
    print(f"Records processed : {total_records}")
    print(f"Training records  : {len(train)}")
    print(f"Testing records   : {len(test)}")
    print(f"Missing before    : {details['missing_values_before']}")
    print(f"Missing after     : {details['missing_values_after']}")
    print(f"Encoded features  : {details['encoded_feature_count']}")
    print(f"Processing time   : {elapsed:.6f} seconds")
    print(f"Records/second    : {total_records / elapsed:.2f}")
    print(f"Training output   : {train_path}")
    print(f"Testing output    : {test_path}")
    print(f"Report output     : {report_path}")
    print("\nPreprocessing completed successfully.")

    return report


if __name__ == "__main__":
    run_preprocessing()
