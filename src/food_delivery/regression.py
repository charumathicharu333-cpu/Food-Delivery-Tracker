
"""
Day 19: Scikit-Learn Regression
Food Delivery Tracker
"""

import json
import time
import tracemalloc
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# Project paths
ROOT = Path(__file__).resolve().parents[2]

DEFAULT_SETTINGS = (
    ROOT / "config" / "food_delivery" / "regression_settings.json"
)


def load_settings(settings_path=DEFAULT_SETTINGS):
    """Load and validate regression settings."""

    path = Path(settings_path)

    if not path.is_absolute():
        path = ROOT / path

    if not path.exists():
        raise FileNotFoundError(
            f"Settings file not found: {path}"
        )

    with path.open("r", encoding="utf-8") as file:
        settings = json.load(file)

    required = [
        "input_file",
        "report_file",
        "model_file",
        "target_column",
        "numeric_features",
        "categorical_features",
        "test_size",
        "random_seed",
    ]

    for key in required:
        if key not in settings:
            raise ValueError(f"Missing setting: {key}")

    if not isinstance(settings["numeric_features"], list):
        raise ValueError("numeric_features must be a list")

    if not isinstance(settings["categorical_features"], list):
        raise ValueError("categorical_features must be a list")

    if (
        not settings["numeric_features"]
        and not settings["categorical_features"]
    ):
        raise ValueError("At least one feature is required")

    test_size = settings["test_size"]

    if (
        isinstance(test_size, bool)
        or not isinstance(test_size, (int, float))
        or not 0.1 <= test_size <= 0.5
    ):
        raise ValueError(
            "test_size must be between 0.1 and 0.5"
        )

    return settings


def resolve_path(value):
    """Resolve project-relative paths."""

    path = Path(value)

    if path.is_absolute():
        return path

    return ROOT / path


def run_regression(settings_path=DEFAULT_SETTINGS):
    """Train, evaluate, save and report the regression model."""

    settings = load_settings(settings_path)

    input_path = resolve_path(settings["input_file"])
    report_path = resolve_path(settings["report_file"])
    model_path = resolve_path(settings["model_file"])

    if not input_path.exists():
        raise FileNotFoundError(
            f"Input dataset not found: {input_path}"
        )

    numeric_features = settings["numeric_features"]
    categorical_features = settings["categorical_features"]

    target = settings["target_column"]

    features = numeric_features + categorical_features

    if len(features) != len(set(features)):
        raise ValueError(
            "Feature columns must not contain duplicates"
        )

    if target in features:
        raise ValueError(
            "Target column cannot also be a feature"
        )

    if not isinstance(target, str) or not target.strip():
        raise ValueError("target_column must be a non-empty string")

    if any(
        not isinstance(column, str) or not column.strip()
        for column in features
    ):
        raise ValueError("Feature names must be non-empty strings")

    start_time = time.perf_counter()

    tracemalloc.start()

    try:

        # -------------------------------------------------
        # 1. Load dataset
        # -------------------------------------------------

        try:
            df = pd.read_csv(input_path)

        except pd.errors.EmptyDataError:
            raise ValueError("Dataset is empty") from None

        if df.empty:
            raise ValueError("Dataset is empty")

        if len(df) < 10:
            raise ValueError(
                "At least 10 records are required"
            )

        # -------------------------------------------------
        # 2. Validate columns
        # -------------------------------------------------

        required_columns = features + [target]

        missing_columns = [
            column
            for column in required_columns
            if column not in df.columns
        ]

        if missing_columns:
            raise ValueError(
                f"Missing required columns: {missing_columns}"
            )

        # -------------------------------------------------
        # 3. Separate features and target
        # -------------------------------------------------

        X = df[features].copy()

        y = pd.to_numeric(
            df[target],
            errors="coerce"
        )

        if y.isna().any():
            raise ValueError(
                "Target column contains missing or non-numeric values"
            )

        if not np.isfinite(y.to_numpy(dtype=float)).all():
            raise ValueError(
                "Target column contains invalid numeric values"
            )

        if y.nunique() < 2:
            raise ValueError(
                "Target column must contain at least two unique values"
            )

        # -------------------------------------------------
        # 4. Convert feature types
        # -------------------------------------------------

        for column in numeric_features:
            X[column] = pd.to_numeric(
                X[column],
                errors="coerce"
            )

            X[column] = X[column].replace(
                [np.inf, -np.inf],
                np.nan
            )

        for column in categorical_features:
            X[column] = X[column].apply(
                lambda value: (
                    str(value) if pd.notna(value) else np.nan
                )
            )

        # -------------------------------------------------
        # 5. Split training and testing data
        # -------------------------------------------------

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=settings["test_size"],
            random_state=settings["random_seed"],
        )

        # -------------------------------------------------
        # 6. Numeric preprocessing
        # -------------------------------------------------

        numeric_pipeline = Pipeline([
            (
                "imputer",
                SimpleImputer(strategy="median")
            ),
            (
                "scaler",
                StandardScaler()
            ),
        ])

        # -------------------------------------------------
        # 7. Categorical preprocessing
        # -------------------------------------------------

        categorical_pipeline = Pipeline([
            (
                "imputer",
                SimpleImputer(strategy="most_frequent")
            ),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore")
            ),
        ])

        # -------------------------------------------------
        # 8. Combine preprocessing pipelines
        # -------------------------------------------------

        transformers = []

        if numeric_features:
            transformers.append(
                (
                    "numeric",
                    numeric_pipeline,
                    numeric_features
                )
            )

        if categorical_features:
            transformers.append(
                (
                    "categorical",
                    categorical_pipeline,
                    categorical_features
                )
            )

        preprocessor = ColumnTransformer(
            transformers=transformers
        )

        # -------------------------------------------------
        # 9. Create Linear Regression model
        # -------------------------------------------------

        model = Pipeline([
            (
                "preprocessor",
                preprocessor
            ),
            (
                "regressor",
                LinearRegression()
            ),
        ])

        # -------------------------------------------------
        # 10. Train model
        # -------------------------------------------------

        fit_start = time.perf_counter()

        model.fit(
            X_train,
            y_train
        )

        fit_time = (
            time.perf_counter() - fit_start
        )

        # -------------------------------------------------
        # 11. Make predictions
        # -------------------------------------------------

        predict_start = time.perf_counter()

        predictions = model.predict(X_test)

        prediction_time = (
            time.perf_counter() - predict_start
        )

        # -------------------------------------------------
        # 12. Evaluate model
        # -------------------------------------------------

        mse = mean_squared_error(
            y_test,
            predictions
        )

        rmse = float(np.sqrt(mse))

        mae = mean_absolute_error(
            y_test,
            predictions
        )

        r2 = r2_score(
            y_test,
            predictions
        )

        # -------------------------------------------------
        # 13. Performance measurements
        # -------------------------------------------------

        total_time = (
            time.perf_counter() - start_time
        )

        _, peak_memory = (
            tracemalloc.get_traced_memory()
        )

        peak_memory_mb = (
            peak_memory / (1024 * 1024)
        )

        records_per_second = (
            len(df) / total_time
            if total_time > 0
            else 0
        )

        # -------------------------------------------------
        # 14. Save trained model
        # -------------------------------------------------

        model_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        joblib.dump(
            model,
            model_path
        )

        # -------------------------------------------------
        # 15. Create regression report
        # -------------------------------------------------

        report = {
            "project": settings.get(
                "project_name",
                "Food Delivery Tracker"
            ),

            "model": "Linear Regression",

            "dataset": str(input_path),

            "total_records": int(len(df)),

            "training_records": int(len(X_train)),

            "testing_records": int(len(X_test)),

            "target_column": target,

            "currency": settings.get(
                "currency",
                "INR"
            ),

            "features": features,

            "numeric_features": numeric_features,

            "categorical_features": categorical_features,

            "metrics": {
                "mse": float(mse),
                "rmse": float(rmse),
                "mae": float(mae),
                "r2_score": float(r2),
            },

            "performance": {
                "fit_time_seconds": float(fit_time),

                "prediction_time_seconds": float(
                    prediction_time
                ),

                "total_time_seconds": float(
                    total_time
                ),

                "records_per_second": float(
                    records_per_second
                ),

                "peak_traced_memory_mb": float(
                    peak_memory_mb
                ),
            },

            "settings": {
                "test_size": settings["test_size"],
                "random_seed": settings["random_seed"],
            },

            "tradeoffs": [
                "Linear Regression is fast and easy to interpret.",

                "One-hot encoding supports categorical features.",

                "Imputation handles missing feature values.",

                "Linear Regression may not capture complex "
                "non-linear patterns.",

                "The target is independently generated in this "
                "dataset, so predictive performance may be limited.",
            ],
        }

        # -------------------------------------------------
        # 16. Save JSON report
        # -------------------------------------------------

        report_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        with report_path.open(
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                report,
                file,
                indent=4
            )

        # -------------------------------------------------
        # 17. Display results
        # -------------------------------------------------

        print("\n===== DAY 19 REGRESSION RESULTS =====")

        print(f"Dataset records : {len(df)}")

        print(f"Training records: {len(X_train)}")

        print(f"Testing records : {len(X_test)}")

        print(f"MSE             : {mse:.4f}")

        print(
            f"RMSE            : {rmse:.4f} "
            f"{report['currency']}"
        )

        print(
            f"MAE             : {mae:.4f} "
            f"{report['currency']}"
        )

        print(f"R2 Score        : {r2:.4f}")

        print(f"Model saved     : {model_path}")

        print(f"Report saved    : {report_path}")

        print(
            f"Fit time        : {fit_time:.4f} seconds"
        )

        print(
            f"Prediction time : {prediction_time:.4f} seconds"
        )

        print(
            f"Total time      : {total_time:.4f} seconds"
        )

        print(
            f"Records/second  : {records_per_second:.2f}"
        )

        print(
            f"Peak memory     : {peak_memory_mb:.2f} MB"
        )

        return report

    finally:

        if tracemalloc.is_tracing():
            tracemalloc.stop()


if __name__ == "__main__":
    run_regression()
