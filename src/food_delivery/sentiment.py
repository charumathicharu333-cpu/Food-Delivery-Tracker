
"""
Day 19 Task 2: Food Delivery Sentiment Classification.

Uses synthetic review text generated from delivery ratings.
Trains a TF-IDF + Linear SVM classifier.
"""

import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC


ROOT = Path(__file__).resolve().parents[2]
SETTINGS_PATH = ROOT / "config/food_delivery/sentiment_settings.json"


REVIEW_TEMPLATES = {
    "negative": [
        "The delivery experience was disappointing and poor.",
        "My food arrived late and the service was frustrating.",
        "The order experience was unsatisfactory.",
        "I am unhappy with this delivery service.",
        "The delivery was delayed and the experience was bad."
    ],
    "neutral": [
        "The delivery experience was average.",
        "The order was completed with ordinary service.",
        "The food delivery experience was acceptable.",
        "The service was neither good nor bad.",
        "The order experience was satisfactory overall."
    ],
    "positive": [
        "The delivery experience was excellent and wonderful.",
        "My food arrived and the service was very good.",
        "I am happy with this delivery experience.",
        "The order was delivered with excellent service.",
        "The food delivery experience was great."
    ]
}


def load_settings():
    """Load and validate external configuration."""
    if not SETTINGS_PATH.exists():
        raise FileNotFoundError(
            f"Settings file not found: {SETTINGS_PATH}"
        )

    with open(SETTINGS_PATH, "r", encoding="utf-8") as file:
        settings = json.load(file)

    required_settings = [
        "input_file",
        "model_output",
        "report_output",
        "target_records",
        "test_size",
        "random_state",
        "max_features",
        "ngram_range",
        "min_df",
        "max_iter",
        "class_labels",
        "required_columns",
    ]

    for key in required_settings:
        if key not in settings:
            raise ValueError(f"Missing setting: {key}")

    if settings["target_records"] <= 0:
        raise ValueError("target_records must be positive")

    if not 0 < settings["test_size"] < 1:
        raise ValueError("test_size must be between 0 and 1")

    if settings["max_features"] <= 0:
        raise ValueError("max_features must be positive")

    if settings["min_df"] <= 0:
        raise ValueError("min_df must be positive")

    if settings["max_iter"] <= 0:
        raise ValueError("max_iter must be positive")

    if (
        not isinstance(settings["ngram_range"], list)
        or len(settings["ngram_range"]) != 2
        or settings["ngram_range"][0] < 1
        or settings["ngram_range"][1] < settings["ngram_range"][0]
    ):
        raise ValueError("Invalid ngram_range")

    return settings


def load_data(settings):
    """Load and validate the delivery dataset."""
    input_path = ROOT / settings["input_file"]

    if not input_path.exists():
        raise FileNotFoundError(
            f"Input dataset not found: {input_path}"
        )

    df = pd.read_csv(input_path)

    if df.empty:
        raise ValueError("Dataset is empty")

    missing_columns = (
        set(settings["required_columns"]) - set(df.columns)
    )

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {sorted(missing_columns)}"
        )

    if len(df) != settings["target_records"]:
        raise ValueError(
            f"Expected {settings['target_records']} records, "
            f"found {len(df)}"
        )

    if df["order_id"].isna().any():
        raise ValueError("order_id contains missing values")

    if df["order_id"].duplicated().any():
        raise ValueError("Duplicate order_id values found")

    ratings = pd.to_numeric(df["rating"], errors="coerce")

    if ratings.isna().any():
        raise ValueError("rating contains missing or invalid values")

    if not ratings.between(1, 5).all():
        raise ValueError("Ratings must be between 1 and 5")

    for column in [
        "restaurant",
        "city",
        "delivery_partner",
        "order_status",
    ]:
        if df[column].isna().any():
            raise ValueError(
                f"{column} contains missing values"
            )

        if df[column].astype(str).str.strip().eq("").any():
            raise ValueError(
                f"{column} contains empty values"
            )

    if not np.isfinite(
        pd.to_numeric(
            df["delivery_time_minutes"],
            errors="coerce"
        )
    ).all():
        raise ValueError("Invalid delivery_time_minutes values")

    df["rating"] = ratings.astype(int)

    return df


def create_reviews(df, settings):
    """
    Create clearly identified synthetic reviews.

    Sentiment labels are derived from customer ratings.
    Review wording is generated from the corresponding
    sentiment category. These are not real customer reviews.
    """
    labels = settings["class_labels"]

    required_classes = {"negative", "neutral", "positive"}

    if set(labels) != required_classes:
        raise ValueError("Invalid sentiment class configuration")

    texts = []
    sentiments = []

    for row in df.itertuples(index=False):
        rating = int(row.rating)

        sentiment = None

        for class_name, rating_values in labels.items():
            if rating in rating_values:
                sentiment = class_name
                break

        if sentiment is None:
            raise ValueError(
                f"No sentiment mapping for rating {rating}"
            )

        templates = REVIEW_TEMPLATES[sentiment]

        # Deterministic template selection.
        template_index = int(row.order_id) % len(templates)
        review = templates[template_index]

        review += (
            f" Restaurant {row.restaurant} in {row.city}."
            f" Delivery partner {row.delivery_partner}."
            f" Order status {row.order_status}."
        )

        texts.append(review)
        sentiments.append(sentiment)

    if len(texts) != len(df):
        raise ValueError("Review generation count mismatch")

    if any(not text.strip() for text in texts):
        raise ValueError("Empty review text generated")

    return pd.DataFrame({
        "review_text": texts,
        "sentiment": sentiments
    })


def train_model(review_df, settings):
    """Train the TF-IDF and Linear SVM classifier."""
    start_time = time.perf_counter()

    X = review_df["review_text"]
    y = review_df["sentiment"]

    if y.nunique() != 3:
        raise ValueError(
            "Dataset must contain all three sentiment classes"
        )

    class_counts = y.value_counts()

    if (class_counts < 2).any():
        raise ValueError(
            "Each sentiment class needs at least two records"
        )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=settings["test_size"],
        random_state=settings["random_state"],
        stratify=y
    )

    vectorizer = TfidfVectorizer(
        max_features=settings["max_features"],
        ngram_range=tuple(settings["ngram_range"]),
        min_df=settings["min_df"],
        lowercase=True,
        strip_accents="unicode"
    )

    X_train_vectorized = vectorizer.fit_transform(X_train)
    X_test_vectorized = vectorizer.transform(X_test)

    model = LinearSVC(
        random_state=settings["random_state"],
        max_iter=settings["max_iter"]
    )

    model.fit(X_train_vectorized, y_train)

    predictions = model.predict(X_test_vectorized)

    training_time = time.perf_counter() - start_time

    metrics = {
        "accuracy": float(
            accuracy_score(y_test, predictions)
        ),
        "classification_report": classification_report(
            y_test,
            predictions,
            labels=["negative", "neutral", "positive"],
            output_dict=True,
            zero_division=0
        ),
        "confusion_matrix": confusion_matrix(
            y_test,
            predictions,
            labels=["negative", "neutral", "positive"]
        ).tolist()
    }

    return (
        vectorizer,
        model,
        metrics,
        training_time,
        len(X_train),
        len(X_test)
    )


def save_outputs(
    vectorizer,
    model,
    metrics,
    settings,
    review_df,
    training_time,
    train_records,
    test_records,
    total_time
):
    """Save model and performance report."""
    model_path = ROOT / settings["model_output"]
    report_path = ROOT / settings["report_output"]

    model_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(
        {
            "vectorizer": vectorizer,
            "model": model,
            "classes": model.classes_.tolist(),
            "model_type": "LinearSVC"
        },
        model_path
    )

    report = {
        "project": "Food Delivery Tracker",
        "task": "Day 19 Task 2 - Sentiment Classification",
        "algorithm": "Linear Support Vector Machine",
        "feature_extraction": "TF-IDF",
        "data_type": "Synthetic review text",
        "labels_derived_from": "Delivery ratings",
        "real_customer_reviews": False,
        "records_processed": len(review_df),
        "training_records": train_records,
        "testing_records": test_records,
        "class_distribution": {
            str(key): int(value)
            for key, value in
            review_df["sentiment"].value_counts().items()
        },
        "metrics": metrics,
        "timings_seconds": {
            "training_and_evaluation": round(
                training_time, 6
            ),
            "total_pipeline": round(total_time, 6)
        },
        "records_per_second": round(
            len(review_df) / total_time, 2
        ) if total_time > 0 else 0,
        "tfidf_features": len(vectorizer.get_feature_names_out()),
        "model_file": settings["model_output"],
        "software": {
            "scikit_learn": sklearn.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__
        },
        "trade_offs": [
            "LinearSVC is efficient for sparse TF-IDF features.",
            "Synthetic reviews do not represent real customer language.",
            "Labels are derived from ratings and are not independently verified.",
            "Real customer reviews are needed to measure real-world performance."
        ]
    }

    with open(report_path, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    return report


def run_pipeline():
    """Execute the complete sentiment classification pipeline."""
    pipeline_start = time.perf_counter()

    print("=" * 60)
    print("DAY 19 TASK 2 - SENTIMENT CLASSIFICATION")
    print("=" * 60)

    settings = load_settings()

    print("\n[1/5] Loading dataset...")
    df = load_data(settings)
    print(f"Records loaded: {len(df)}")

    print("\n[2/5] Generating synthetic reviews...")
    review_df = create_reviews(df, settings)
    print("Review generation completed.")

    print("\n[3/5] Training TF-IDF + Linear SVM...")
    (
        vectorizer,
        model,
        metrics,
        training_time,
        train_records,
        test_records
    ) = train_model(review_df, settings)

    print("\n[4/5] Evaluation results...")
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"Training records: {train_records}")
    print(f"Testing records: {test_records}")

    pipeline_time = time.perf_counter() - pipeline_start

    print("\n[5/5] Saving model and report...")
    report = save_outputs(
        vectorizer,
        model,
        metrics,
        settings,
        review_df,
        training_time,
        train_records,
        test_records,
        pipeline_time
    )

    print("\n" + "=" * 60)
    print("SENTIMENT CLASSIFICATION COMPLETED")
    print("=" * 60)
    print(f"Records processed : {report['records_processed']}")
    print(f"Accuracy          : {metrics['accuracy']:.4f}")
    print(f"Training time     : {training_time:.6f} seconds")
    print(f"Total time        : {pipeline_time:.6f} seconds")
    print(
        f"Records/second    : "
        f"{report['records_per_second']:.2f}"
    )
    print(f"Model saved       : {settings['model_output']}")
    print(f"Report saved      : {settings['report_output']}")


if __name__ == "__main__":
    try:
        run_pipeline()
    except (ValueError, FileNotFoundError, json.JSONDecodeError) as error:
        print(f"\nERROR: {error}")
        raise SystemExit(1)
    except Exception as error:
        print(f"\nUNEXPECTED ERROR: {error}")
        raise SystemExit(1)
