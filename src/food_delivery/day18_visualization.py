
"""Day 18 Task 2: Exploratory Data Visualizations.

Food Delivery Tracker
- Scatter plot
- Pearson correlation heatmap
- Histograms
- KDE distribution curves
- 30,000-record performance benchmark
- JSON report
"""

import json
import time
import tracemalloc
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns


ROOT = Path(__file__).resolve().parents[2]

SETTINGS_FILE = (
    ROOT / "config" / "food_delivery" / "visualization_settings.json"
)


def resolve_path(path):
    """Resolve a configured path relative to project root."""
    path = Path(path)

    if path.is_absolute():
        return path

    return ROOT / path


def load_settings():
    """Load and validate external visualization settings."""

    try:
        with SETTINGS_FILE.open("r", encoding="utf-8") as file:
            settings = json.load(file)

    except FileNotFoundError as exc:
        raise FileNotFoundError(
            f"Settings file not found: {SETTINGS_FILE}"
        ) from exc

    except json.JSONDecodeError as exc:
        raise ValueError(
            "Visualization settings contain invalid JSON."
        ) from exc

    required = [
        "project_name",
        "input_file",
        "output_directory",
        "report_file",
        "target_records",
        "numeric_columns",
        "scatter_x",
        "scatter_y",
        "distribution_columns",
        "missing_value_strategy",
        "figure_dpi",
        "figure_width",
        "figure_height",
        "kde_enabled"
    ]

    for key in required:
        if key not in settings:
            raise ValueError(f"Missing configuration setting: {key}")

    if settings["missing_value_strategy"] != "median":
        raise ValueError("Only median missing-value strategy is supported.")

    if not isinstance(settings["numeric_columns"], list):
        raise ValueError("numeric_columns must be a list.")

    if not settings["numeric_columns"]:
        raise ValueError("At least one numeric column is required.")

    if not isinstance(settings["distribution_columns"], list):
        raise ValueError("distribution_columns must be a list.")

    if not settings["distribution_columns"]:
        raise ValueError("At least one distribution column is required.")

    if not isinstance(settings["kde_enabled"], bool):
        raise ValueError("kde_enabled must be true or false.")

    if not isinstance(settings["target_records"], int):
        raise ValueError("target_records must be an integer.")

    if settings["target_records"] < 2:
        raise ValueError("target_records must be at least 2.")

    return settings


def prepare_data(data, numeric_columns, strategy="median"):
    """Convert numeric features and fill missing values using median.

    Infinite values and columns containing no valid numeric values
    are rejected. The input DataFrame is not modified.
    """

    if not isinstance(data, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    if data.empty:
        raise ValueError("Input dataset cannot be empty.")

    if not numeric_columns:
        raise ValueError("Numeric columns cannot be empty.")

    if strategy != "median":
        raise ValueError("Unsupported missing-value strategy.")

    result = data.copy()
    missing_report = {}

    for column in numeric_columns:

        if column not in result.columns:
            raise ValueError(f"Missing numeric column: {column}")

        try:
            result[column] = pd.to_numeric(
                result[column],
                errors="raise"
            )
        except (ValueError, TypeError) as exc:
            raise ValueError(
                f"Column must contain numeric values: {column}"
            ) from exc

        if result[column].notna().sum() == 0:
            raise ValueError(
                f"Column contains no valid numeric values: {column}"
            )

        values = result[column].dropna().to_numpy(dtype=float)

        if not np.isfinite(values).all():
            raise ValueError(
                f"Infinite values found in: {column}"
            )

        missing_count = int(result[column].isna().sum())

        if missing_count:
            median_value = result[column].median()

            if not np.isfinite(median_value):
                raise ValueError(
                    f"Invalid median calculated for: {column}"
                )

            result[column] = result[column].fillna(median_value)

        missing_report[column] = {
            "missing_values_found": missing_count,
            "missing_values_filled": missing_count,
            "strategy": strategy
        }

    return result, missing_report


def validate_data(data, numeric_columns):
    """Strictly validate numeric visualization features."""

    if not isinstance(data, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    if data.empty:
        raise ValueError("Input dataset cannot be empty.")

    if len(data) < 2:
        raise ValueError("At least two records are required.")

    if not numeric_columns:
        raise ValueError("Numeric columns cannot be empty.")

    for column in numeric_columns:

        if column not in data.columns:
            raise ValueError(
                f"Missing numeric column: {column}"
            )

        if not pd.api.types.is_numeric_dtype(data[column]):
            raise ValueError(
                f"Column must be numeric: {column}"
            )

        if data[column].isna().any():
            raise ValueError(
                f"Missing values found in: {column}"
            )

        values = data[column].to_numpy(dtype=float)

        if not np.isfinite(values).all():
            raise ValueError(
                f"Infinite values found in: {column}"
            )

        if data[column].nunique() < 2:
            raise ValueError(
                f"Column needs at least two distinct values: {column}"
            )

    return True


def create_visualizations(data, settings):
    """Generate and save four visualization charts."""

    numeric_columns = settings["numeric_columns"]

    validate_data(data, numeric_columns)

    scatter_x = settings["scatter_x"]
    scatter_y = settings["scatter_y"]
    distributions = settings["distribution_columns"]

    if scatter_x not in numeric_columns:
        raise ValueError(
            "Scatter plot columns must be numeric features."
        )

    if scatter_y not in numeric_columns:
        raise ValueError(
            "Scatter plot columns must be numeric features."
        )

    if scatter_x == scatter_y:
        raise ValueError(
            "Scatter plot requires two different columns."
        )

    if not distributions:
        raise ValueError(
            "At least one distribution column is required."
        )

    for column in distributions:
        if column not in numeric_columns:
            raise ValueError(
                f"Invalid distribution column: {column}"
            )

    dpi = int(settings["figure_dpi"])
    width = float(settings["figure_width"])
    height = float(settings["figure_height"])

    if dpi <= 0 or width <= 0 or height <= 0:
        raise ValueError(
            "Figure dimensions and DPI must be positive."
        )

    output_dir = resolve_path(settings["output_directory"])
    output_dir.mkdir(parents=True, exist_ok=True)

    sns.set_theme(style="whitegrid")

    charts = []

    try:
        # Chart 1: Scatter plot
        fig, ax = plt.subplots(figsize=(width, height))

        sns.scatterplot(
            data=data,
            x=scatter_x,
            y=scatter_y,
            alpha=0.4,
            s=18,
            ax=ax
        )

        ax.set_title(
            f"{scatter_x} vs {scatter_y}"
        )

        ax.set_xlabel(
            scatter_x.replace("_", " ").title()
        )

        ax.set_ylabel(
            scatter_y.replace("_", " ").title()
        )

        fig.tight_layout()

        filename = "01_scatter_plot.png"
        fig.savefig(
            output_dir / filename,
            dpi=dpi,
            bbox_inches="tight"
        )

        plt.close(fig)
        charts.append(filename)

        # Chart 2: Correlation heatmap
        correlation = data[numeric_columns].corr(
            method="pearson"
        )

        fig, ax = plt.subplots(figsize=(width, height))

        sns.heatmap(
            correlation,
            annot=True,
            cmap="coolwarm",
            fmt=".2f",
            vmin=-1,
            vmax=1,
            center=0,
            square=True,
            ax=ax
        )

        ax.set_title(
            "Food Delivery Feature Correlation Heatmap"
        )

        fig.tight_layout()

        filename = "02_correlation_heatmap.png"
        fig.savefig(
            output_dir / filename,
            dpi=dpi,
            bbox_inches="tight"
        )

        plt.close(fig)
        charts.append(filename)

        # Charts 3 and 4: Distribution curves
        for index, column in enumerate(
            distributions,
            start=3
        ):

            fig, ax = plt.subplots(
                figsize=(width, height)
            )

            sns.histplot(
                data[column],
                bins=30,
                kde=settings["kde_enabled"],
                stat="density",
                ax=ax
            )

            ax.set_title(
                f"Distribution of {column}"
            )

            ax.set_xlabel(
                column.replace("_", " ").title()
            )

            ax.set_ylabel("Density")

            fig.tight_layout()

            filename = (
                f"{index:02d}_{column}_distribution.png"
            )

            fig.savefig(
                output_dir / filename,
                dpi=dpi,
                bbox_inches="tight"
            )

            plt.close(fig)
            charts.append(filename)

        return {
            "charts": charts,
            "correlation": correlation.round(4).to_dict()
        }

    except Exception:
        plt.close("all")
        raise

    finally:
        plt.close("all")


def run_visualization():
    """Execute visualization pipeline and performance benchmark."""

    settings = load_settings()

    input_path = resolve_path(settings["input_file"])
    report_path = resolve_path(settings["report_file"])

    if not input_path.is_file():
        raise FileNotFoundError(
            f"Input CSV not found: {input_path}"
        )

    tracemalloc.start()
    start_time = time.perf_counter()

    try:
        data = pd.read_csv(input_path)

        original_records = len(data)

        if original_records < settings["target_records"]:
            raise ValueError(
                f"Expected at least {settings['target_records']} "
                f"records, but found {original_records}."
            )

        # Explicit missing-value handling
        prepared_data, missing_report = prepare_data(
            data,
            settings["numeric_columns"],
            settings["missing_value_strategy"]
        )

        # Strict validation after preparation
        validate_data(
            prepared_data,
            settings["numeric_columns"]
        )

        result = create_visualizations(
            prepared_data,
            settings
        )

        elapsed = time.perf_counter() - start_time

        _, peak_memory = tracemalloc.get_traced_memory()

        dataframe_memory = (
            prepared_data.memory_usage(deep=True).sum()
            / (1024 ** 2)
        )

        report = {
            "project": settings["project_name"],
            "task": (
                "Day 18 Task 2 - Exploratory Data Visualizations"
            ),
            "status": "success",
            "records_processed": int(len(prepared_data)),
            "target_records": settings["target_records"],
            "original_records": int(original_records),
            "numeric_columns": settings["numeric_columns"],
            "missing_value_report": missing_report,
            "charts_generated": len(result["charts"]),
            "chart_files": result["charts"],
            "correlation_matrix": result["correlation"],
            "processing_time_seconds": round(elapsed, 6),
            "records_per_second": round(
                len(prepared_data) / elapsed
                if elapsed > 0 else 0,
                2
            ),
            "peak_traced_memory_mb": round(
                peak_memory / (1024 ** 2),
                3
            ),
            "dataframe_memory_mb": round(
                dataframe_memory,
                3
            )
        }

        report_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        with report_path.open(
            "w",
            encoding="utf-8"
        ) as file:
            json.dump(report, file, indent=4)

        print("\n" + "=" * 55)
        print("DAY 18 TASK 2 - VISUALIZATION REPORT")
        print("=" * 55)

        print(
            f"Records processed : {len(prepared_data)}"
        )

        print(
            f"Charts generated  : {len(result['charts'])}"
        )

        print(
            f"Processing time   : {elapsed:.6f} seconds"
        )

        print(
            f"Records/second    : {report['records_per_second']}"
        )

        print(
            f"Peak traced memory: "
            f"{report['peak_traced_memory_mb']} MB"
        )

        print(
            f"DataFrame memory  : {report['dataframe_memory_mb']} MB"
        )

        print("\nGenerated charts:")

        for chart in result["charts"]:
            print(f"  - {chart}")

        print(f"\nReport saved: {report_path}")
        print("=" * 55)

        return report

    finally:
        tracemalloc.stop()


if __name__ == "__main__":

    try:
        run_visualization()

    except (
        ValueError,
        TypeError,
        FileNotFoundError,
        OSError
    ) as error:

        print(f"\nERROR: {error}")
        raise SystemExit(1)
