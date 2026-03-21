from __future__ import annotations

import datetime as dt
import sys
import unittest
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from real_estate_dashboard.gold.validation import build_validation_report


class GoldValidationTests(unittest.TestCase):
    def test_duplicate_detection_on_month_end(self) -> None:
        df = pl.DataFrame(
            {
                "month_end": [dt.datetime(2025, 1, 31), dt.datetime(2025, 1, 31)],
                "market_name": ["Atlanta Metro", "Atlanta Metro"],
                "market_code": ["12060", "12060"],
                "mortgage_rate_monthly_avg": [6.0, 6.1],
                "some_col": [1.0, 2.0],
            }
        )

        report = build_validation_report(
            output_dataframe=df,
            unique_key_columns=("month_end",),
            required_non_null_columns=("month_end", "market_name", "market_code", "mortgage_rate_monthly_avg"),
        )

        self.assertEqual(1, report["duplicate_count_on_keys"])

    def test_required_non_null_failures_are_reported(self) -> None:
        df = pl.DataFrame(
            {
                "month_end": [dt.datetime(2025, 1, 31), dt.datetime(2025, 2, 28)],
                "market_name": ["Atlanta Metro", None],
                "market_code": ["12060", "12060"],
                "mortgage_rate_monthly_avg": [6.0, None],
            }
        )

        report = build_validation_report(
            output_dataframe=df,
            unique_key_columns=("month_end",),
            required_non_null_columns=("month_end", "market_name", "market_code", "mortgage_rate_monthly_avg"),
        )

        self.assertEqual({"market_name": 1, "mortgage_rate_monthly_avg": 1}, report["required_non_null_failures"])

    def test_missing_unique_key_column_raises_explicit_error(self) -> None:
        df = pl.DataFrame(
            {
                "not_month_end": [dt.datetime(2025, 1, 31)],
                "market_name": ["Atlanta Metro"],
                "market_code": ["12060"],
                "mortgage_rate_monthly_avg": [6.0],
            }
        )

        with self.assertRaisesRegex(ValueError, r"unique_key_columns includes missing columns"):
            build_validation_report(
                output_dataframe=df,
                unique_key_columns=("month_end",),
                required_non_null_columns=("month_end", "market_name", "market_code", "mortgage_rate_monthly_avg"),
            )

    def test_null_counts_dictionary_contains_only_non_zero_entries(self) -> None:
        df = pl.DataFrame(
            {
                "month_end": [dt.datetime(2025, 1, 31), dt.datetime(2025, 2, 28)],
                "market_name": ["Atlanta Metro", "Atlanta Metro"],
                "market_code": ["12060", "12060"],
                "mortgage_rate_monthly_avg": [6.0, 6.1],
                "nullable_col": [1.0, None],
                "no_null_col": [10.0, 20.0],
            }
        )

        report = build_validation_report(
            output_dataframe=df,
            unique_key_columns=("month_end",),
            required_non_null_columns=("month_end", "market_name", "market_code", "mortgage_rate_monthly_avg"),
        )

        self.assertIn("nullable_col", report["null_counts_non_zero"])
        self.assertNotIn("no_null_col", report["null_counts_non_zero"])


if __name__ == "__main__":
    unittest.main()
