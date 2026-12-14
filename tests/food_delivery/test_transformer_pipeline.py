
"""Tests for the Food Delivery Transformer pipeline."""

import copy

import pandas as pd
import pytest

from src.food_delivery.transformer_pipeline import (
    load_settings,
    validate_data,
    build_prompt,
    generate_summaries,
)


@pytest.fixture
def settings():
    """Load project settings."""
    return load_settings()


@pytest.fixture
def sample_data():
    """Create a small valid dataset for testing."""
    return pd.DataFrame({
        "order_id": [100001, 100002, 100003],
        "restaurant": ["Subway", "Dominos", "Annapoorna"],
        "city": ["Salem", "Coimbatore", "Tiruppur"],
        "delivery_time_minutes": [35, 45, 30],
        "order_status": ["Delivered", "Delivered", "Preparing"],
        "rating": [4.0, 3.0, 5.0],
    })


def test_load_settings(settings):
    assert settings["model"]["model_name"] == "google/flan-t5-small"
    assert settings["generation"]["batch_size"] > 0
    assert settings["data"]["target_records"] == 40000


def test_validate_valid_data(sample_data, settings):
    result = validate_data(sample_data, settings)

    assert len(result) == 3
    assert result["order_id"].is_unique


def test_validate_rejects_non_dataframe(settings):
    with pytest.raises(TypeError, match="pandas DataFrame"):
        validate_data(["invalid"], settings)


def test_validate_rejects_empty_data(settings):
    with pytest.raises(ValueError, match="empty"):
        validate_data(pd.DataFrame(), settings)


def test_validate_rejects_missing_column(sample_data, settings):
    data = sample_data.drop(columns=["rating"])

    with pytest.raises(ValueError, match="Missing required columns"):
        validate_data(data, settings)


def test_validate_rejects_missing_values(sample_data, settings):
    data = sample_data.copy()
    data.loc[0, "restaurant"] = None

    with pytest.raises(ValueError, match="Missing values"):
        validate_data(data, settings)


def test_validate_rejects_negative_delivery_time(sample_data, settings):
    data = sample_data.copy()
    data.loc[0, "delivery_time_minutes"] = -5

    with pytest.raises(ValueError, match="cannot be negative"):
        validate_data(data, settings)


@pytest.mark.parametrize("invalid_rating", [0, 6, -1, 5.5])
def test_validate_rejects_invalid_rating(
    sample_data, settings, invalid_rating
):
    data = sample_data.copy()
    data.loc[0, "rating"] = invalid_rating

    with pytest.raises(ValueError, match="Ratings must be between 1 and 5"):
        validate_data(data, settings)


def test_validate_rejects_duplicate_order_ids(sample_data, settings):
    data = sample_data.copy()
    data.loc[1, "order_id"] = data.loc[0, "order_id"]

    with pytest.raises(ValueError, match="Duplicate order IDs"):
        validate_data(data, settings)


def test_build_prompt_contains_order_information(sample_data):
    order = sample_data.iloc[0].to_dict()
    prompt = build_prompt(order)

    assert "Subway" in prompt
    assert "Salem" in prompt
    assert "35" in prompt
    assert "Delivered" in prompt
    assert "4.0" in prompt


def test_generate_summaries_with_fake_generator(
    sample_data, settings
):
    test_settings = copy.deepcopy(settings)
    test_settings["generation"]["batch_size"] = 2

    def fake_generator(prompts, **kwargs):
        return [
            {"generated_text": f" Summary {index + 1} "}
            for index, _ in enumerate(prompts)
        ]

    summaries, elapsed = generate_summaries(
        sample_data,
        fake_generator,
        test_settings,
    )

    assert len(summaries) == 3
    assert summaries == [
        "Summary 1",
        "Summary 2",
        "Summary 1",
    ]
    assert elapsed >= 0


def test_generate_summaries_rejects_wrong_output_count(
    sample_data, settings
):
    def incomplete_generator(prompts, **kwargs):
        return []

    with pytest.raises(
        RuntimeError,
        match="Generated summary count does not match input",
    ):
        generate_summaries(
            sample_data,
            incomplete_generator,
            settings,
        )
