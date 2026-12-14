
"""HuggingFace Transformer pipeline for food delivery summaries."""

import json
import logging
import time
from pathlib import Path

import pandas as pd
from transformers import pipeline


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SETTINGS_PATH = (
    PROJECT_ROOT
    / "config"
    / "food_delivery"
    / "transformer_settings.json"
)


def load_settings():
    """Load and validate external JSON settings."""
    if not SETTINGS_PATH.is_file():
        raise FileNotFoundError(f"Settings file not found: {SETTINGS_PATH}")

    with SETTINGS_PATH.open("r", encoding="utf-8") as file:
        settings = json.load(file)

    batch_size = settings["generation"]["batch_size"]
    if not isinstance(batch_size, int) or batch_size <= 0:
        raise ValueError("batch_size must be a positive integer")

    if settings["data"]["target_records"] <= 0:
        raise ValueError("target_records must be positive")

    return settings


def setup_logging(settings):
    """Configure application logging."""
    logging.basicConfig(
        level=getattr(
            logging,
            settings["logging"]["level"].upper(),
            logging.INFO,
        ),
        format="%(asctime)s | %(levelname)s | %(message)s",
        force=True,
    )


def validate_data(data, settings):
    """Validate prepared food delivery data."""
    if not isinstance(data, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame")

    if data.empty:
        raise ValueError("Input dataset is empty")

    required = settings["data"]["required_columns"]
    missing = sorted(set(required) - set(data.columns))

    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    data = data.copy()

    for column in required:
        if data[column].isna().any():
            raise ValueError(
                f"Missing values found in required column: {column}"
            )

    data["delivery_time_minutes"] = pd.to_numeric(
        data["delivery_time_minutes"], errors="raise"
    )
    data["rating"] = pd.to_numeric(data["rating"], errors="raise")

    if (data["delivery_time_minutes"] < 0).any():
        raise ValueError("Delivery time cannot be negative")

    if not data["rating"].between(1, 5).all():
        raise ValueError("Ratings must be between 1 and 5")

    if data["order_id"].duplicated().any():
        raise ValueError("Duplicate order IDs found")

    return data


def build_prompt(order):
    """Create a factual summary prompt for one order."""
    return (
        "Generate one short factual food delivery status summary. "
        "Do not invent information. "
        f"Restaurant: {order['restaurant']}. "
        f"City: {order['city']}. "
        f"Delivery time: {order['delivery_time_minutes']} minutes. "
        f"Status: {order['order_status']}. "
        f"Rating: {order['rating']} out of 5."
    )


def create_generator(settings):
    """Load the HuggingFace text-to-text generation pipeline."""
    model = settings["model"]
    cache_dir = Path(model["cache_dir"])
    cache_dir.mkdir(parents=True, exist_ok=True)

    return pipeline(
        task=model["pipeline_task"],
        model=model["model_name"],
        device=model["device"],
        model_kwargs={"cache_dir": str(cache_dir)},
    )


def generate_summaries(data, generator, settings):
    """Generate summaries in batches and measure generation time."""
    generation = settings["generation"]
    batch_size = generation["batch_size"]

    prompts = [
        build_prompt(row)
        for row in data.to_dict(orient="records")
    ]

    summaries = []
    start_time = time.perf_counter()

    for start_index in range(0, len(prompts), batch_size):
        batch = prompts[start_index:start_index + batch_size]

        outputs = generator(
            batch,
            batch_size=batch_size,
            max_new_tokens=generation["max_new_tokens"],
            num_beams=generation["num_beams"],
            do_sample=generation["do_sample"],
            truncation=True,
        )

        summaries.extend(
            output["generated_text"].strip()
            for output in outputs
        )

        processed = min(start_index + len(batch), len(prompts))
        if processed % 1000 == 0 or processed == len(prompts):
            logging.info(
                "Generated %s/%s summaries",
                processed,
                len(prompts),
            )

    elapsed = time.perf_counter() - start_time

    if len(summaries) != len(data):
        raise RuntimeError("Generated summary count does not match input")

    return summaries, elapsed


def run_pipeline():
    """Execute the complete Transformer workflow."""
    settings = load_settings()
    setup_logging(settings)
    logger = logging.getLogger(__name__)

    input_path = (
        PROJECT_ROOT / settings["data"]["prepared_input_path"]
    )
    output_path = PROJECT_ROOT / settings["data"]["output_path"]
    report_path = PROJECT_ROOT / settings["logging"]["report_path"]

    if not input_path.is_file():
        raise FileNotFoundError(f"Prepared dataset not found: {input_path}")

    logger.info("Reading prepared food delivery dataset")
    data = pd.read_csv(input_path)
    data = validate_data(data, settings)

    target = settings["data"]["target_records"]

    if len(data) != target:
        raise ValueError(
            f"Expected exactly {target} records; found {len(data)}"
        )

    logger.info("Validated %s records", len(data))

    load_start = time.perf_counter()
    generator = create_generator(settings)
    model_load_seconds = time.perf_counter() - load_start

    logger.info("Transformer model loaded")

    summaries, generation_seconds = generate_summaries(
        data,
        generator,
        settings,
    )

    data["ai_summary"] = summaries

    output_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    data.to_csv(output_path, index=False)

    total_seconds = model_load_seconds + generation_seconds

    report = {
        "records_processed": len(data),
        "original_records": int((~data["is_synthetic"]).sum()),
        "synthetic_records": int(data["is_synthetic"].sum()),
        "model_name": settings["model"]["model_name"],
        "model_load_seconds": round(model_load_seconds, 4),
        "generation_seconds": round(generation_seconds, 4),
        "total_seconds": round(total_seconds, 4),
        "records_per_second": round(
            len(data) / generation_seconds, 4
        ) if generation_seconds > 0 else None,
        "batch_size": settings["generation"]["batch_size"],
        "device": settings["model"]["device"],
        "output_file": str(output_path.relative_to(PROJECT_ROOT)),
    }

    with report_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    logger.info("Transformer processing completed")
    logger.info("Generation time: %.2f seconds", generation_seconds)
    logger.info(
        "Throughput: %.2f records/second",
        report["records_per_second"],
    )

    return report


if __name__ == "__main__":
    result = run_pipeline()
    print(json.dumps(result, indent=4))
