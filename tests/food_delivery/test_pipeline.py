
import json
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from src.food_delivery.generate_data import generate_data
from src.food_delivery.preprocessing import run_pipeline


ROOT = Path(__file__).resolve().parents[2]


class TestFoodDeliveryTracker(unittest.TestCase):

    def test_generate_25000_records(self):
        df = generate_data()
        self.assertEqual(len(df), 25000)

    def test_generated_columns(self):
        df = pd.read_csv(
            ROOT / "data" / "food_delivery" / "orders.csv"
        )

        self.assertEqual(len(df.columns), 10)
        self.assertIn("order_id", df.columns)
        self.assertIn("restaurant", df.columns)

    def test_order_ids_are_unique(self):
        df = pd.read_csv(
            ROOT / "data" / "food_delivery" / "orders.csv"
        )

        self.assertTrue(df["order_id"].is_unique)

    def test_cleaned_data_has_no_missing_values(self):
        report = run_pipeline()

        self.assertEqual(report["missing_values_after"], 0)

    def test_cleaned_data_has_25000_records(self):
        report = run_pipeline()

        self.assertEqual(report["cleaned_records"], 25000)

    def test_cleaned_file_exists(self):
        run_pipeline()

        path = ROOT / "data" / "food_delivery" / "cleaned_orders.csv"
        self.assertTrue(path.exists())

    def test_report_exists(self):
        run_pipeline()

        path = ROOT / "reports" / "food_delivery" / "pipeline_report.json"
        self.assertTrue(path.exists())

    def test_duplicate_order_ids_are_removed(self):
        settings_path = ROOT / "config" / "food_delivery" / "settings.json"

        with open(settings_path, encoding="utf-8") as file:
            settings = json.load(file)

        input_path = ROOT / settings["output_file"]
        original = pd.read_csv(input_path)

        duplicate_data = pd.concat(
            [original, original.iloc[[0]]],
            ignore_index=True
        )
        duplicate_data.to_csv(input_path, index=False)

        try:
            report = run_pipeline()
            self.assertEqual(report["duplicate_records_removed"], 1)
            self.assertEqual(report["cleaned_records"], 25000)
        finally:
            original.to_csv(input_path, index=False)

    def test_missing_input_file(self):
        with patch(
            "src.food_delivery.preprocessing.load_settings",
            return_value={
                "project_name": "Food Delivery Tracker",
                "output_file": "data/food_delivery/missing.csv",
                "cleaned_file": "data/food_delivery/test_cleaned.csv",
                "report_file": "reports/food_delivery/test_report.json"
            }
        ):
            with self.assertRaises(FileNotFoundError):
                run_pipeline()


if __name__ == "__main__":
    unittest.main()
