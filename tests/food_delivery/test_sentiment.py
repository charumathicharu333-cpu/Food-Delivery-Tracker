
"""Tests for Day 19 Task 2 sentiment classification."""

import json

import pandas as pd
import pytest

from src.food_delivery import sentiment


@pytest.fixture
def settings():
    return {
        "input_file": "input.csv",
        "model_output": "models/model.joblib",
        "report_output": "reports/report.json",
        "target_records": 30,
        "test_size": 0.2,
        "random_state": 42,
        "max_features": 500,
        "ngram_range": [1, 2],
        "min_df": 1,
        "max_iter": 2000,
        "class_labels": {
            "negative": [1, 2],
            "neutral": [3],
            "positive": [4, 5]
        },
        "required_columns": [
            "order_id",
            "restaurant",
            "city",
            "delivery_partner",
            "delivery_time_minutes",
            "rating",
            "order_status"
        ]
    }


@pytest.fixture
def sample_data():
    rows = []

    for i in range(30):
        rows.append({
            "order_id": 100001 + i,
            "restaurant": "Restaurant_A",
            "city": "Coimbatore",
            "delivery_partner": "Partner_A",
            "delivery_time_minutes": 30 + i,
            "rating": [1, 2, 3, 4, 5][i % 5],
            "order_status": "Delivered"
        })

    return pd.DataFrame(rows)


def test_load_settings_success(monkeypatch, tmp_path, settings):
    path = tmp_path / "settings.json"
    path.write_text(json.dumps(settings), encoding="utf-8")

    monkeypatch.setattr(sentiment, "SETTINGS_PATH", path)

    result = sentiment.load_settings()

    assert result["target_records"] == 30


def test_missing_settings_file(monkeypatch, tmp_path):
    monkeypatch.setattr(
        sentiment,
        "SETTINGS_PATH",
        tmp_path / "missing.json"
    )

    with pytest.raises(FileNotFoundError):
        sentiment.load_settings()


def test_invalid_test_size(monkeypatch, tmp_path, settings):
    settings["test_size"] = 1.5

    path = tmp_path / "settings.json"
    path.write_text(json.dumps(settings), encoding="utf-8")

    monkeypatch.setattr(sentiment, "SETTINGS_PATH", path)

    with pytest.raises(ValueError, match="test_size"):
        sentiment.load_settings()


def test_load_data_success(
    monkeypatch, tmp_path, sample_data, settings
):
    sample_data.to_csv(tmp_path / "input.csv", index=False)

    monkeypatch.setattr(sentiment, "ROOT", tmp_path)

    result = sentiment.load_data(settings)

    assert len(result) == 30
    assert result["rating"].between(1, 5).all()


def test_empty_dataset_rejected(
    monkeypatch, tmp_path, settings
):
    pd.DataFrame(
        columns=settings["required_columns"]
    ).to_csv(tmp_path / "input.csv", index=False)

    monkeypatch.setattr(sentiment, "ROOT", tmp_path)

    with pytest.raises(ValueError, match="empty"):
        sentiment.load_data(settings)


def test_missing_column_rejected(
    monkeypatch, tmp_path, sample_data, settings
):
    sample_data.drop(columns=["city"]).to_csv(
        tmp_path / "input.csv",
        index=False
    )

    monkeypatch.setattr(sentiment, "ROOT", tmp_path)

    with pytest.raises(
        ValueError,
        match="Missing required columns"
    ):
        sentiment.load_data(settings)


def test_duplicate_order_ids_rejected(
    monkeypatch, tmp_path, sample_data, settings
):
    sample_data.loc[1, "order_id"] = sample_data.loc[0, "order_id"]

    sample_data.to_csv(tmp_path / "input.csv", index=False)

    monkeypatch.setattr(sentiment, "ROOT", tmp_path)

    with pytest.raises(ValueError, match="Duplicate"):
        sentiment.load_data(settings)


def test_invalid_rating_rejected(
    monkeypatch, tmp_path, sample_data, settings
):
    sample_data.loc[0, "rating"] = 8

    sample_data.to_csv(tmp_path / "input.csv", index=False)

    monkeypatch.setattr(sentiment, "ROOT", tmp_path)

    with pytest.raises(ValueError, match="between 1 and 5"):
        sentiment.load_data(settings)


def test_review_generation(sample_data, settings):
    reviews = sentiment.create_reviews(sample_data, settings)

    assert len(reviews) == 30
    assert reviews["review_text"].notna().all()

    assert set(reviews["sentiment"].unique()) == {
        "negative",
        "neutral",
        "positive"
    }


def test_invalid_sentiment_mapping(sample_data, settings):
    settings["class_labels"] = {
        "positive": [4, 5]
    }

    with pytest.raises(
        ValueError,
        match="configuration"
    ):
        sentiment.create_reviews(sample_data, settings)


def test_model_training(sample_data, settings):
    reviews = sentiment.create_reviews(sample_data, settings)

    (
        vectorizer,
        model,
        metrics,
        duration,
        train,
        test
    ) = sentiment.train_model(reviews, settings)

    assert model is not None
    assert vectorizer is not None

    assert 0 <= metrics["accuracy"] <= 1
    assert duration > 0

    assert train == 24
    assert test == 6


def test_model_requires_all_classes(settings):
    reviews = pd.DataFrame({
        "review_text": ["good service"] * 10,
        "sentiment": ["positive"] * 10
    })

    with pytest.raises(ValueError, match="all three"):
        sentiment.train_model(reviews, settings)


def test_missing_input_file(
    monkeypatch, tmp_path, settings
):
    monkeypatch.setattr(sentiment, "ROOT", tmp_path)

    with pytest.raises(FileNotFoundError, match="Input dataset"):
        sentiment.load_data(settings)


def test_missing_rating_rejected(
    monkeypatch, tmp_path, sample_data, settings
):
    sample_data.loc[0, "rating"] = None

    sample_data.to_csv(tmp_path / "input.csv", index=False)

    monkeypatch.setattr(sentiment, "ROOT", tmp_path)

    with pytest.raises(ValueError, match="rating"):
        sentiment.load_data(settings)


def test_empty_restaurant_rejected(
    monkeypatch, tmp_path, sample_data, settings
):
    sample_data.loc[0, "restaurant"] = "   "

    sample_data.to_csv(tmp_path / "input.csv", index=False)

    monkeypatch.setattr(sentiment, "ROOT", tmp_path)

    with pytest.raises(ValueError, match="empty"):
        sentiment.load_data(settings)


def test_wrong_record_count_rejected(
    monkeypatch, tmp_path, sample_data, settings
):
    sample_data = sample_data.iloc[:-1]

    sample_data.to_csv(tmp_path / "input.csv", index=False)

    monkeypatch.setattr(sentiment, "ROOT", tmp_path)

    with pytest.raises(ValueError, match="Expected"):
        sentiment.load_data(settings)
