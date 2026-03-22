from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import polars as pl
import yaml

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from real_estate_dashboard.silver.silver_runner import _run_dataset
from real_estate_dashboard.silver.config_loader import (
    SilverDatasetConfig,
    SilverReshapeConfig,
    load_silver_config,
)
from real_estate_dashboard.silver.transforms import run_silver_transforms


class SilverPipelineTests(unittest.TestCase):
    def test_run_dataset_writes_partition_and_validation_log(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            project_root = Path(temp_dir)
            snapshot_date = "2026-03-10"
            bronze_partition = (
                project_root / "data" / "bronze" / "fred" / "mortgage_rates" / f"snapshot_date={snapshot_date}"
            )
            bronze_partition.mkdir(parents=True, exist_ok=True)
            bronze_df = pl.DataFrame(
                [
                    {
                        "date": "2026-03-01",
                        "value": "6.7",
                        "series_id": "  MORTGAGE30US  ",
                        "_meta_snapshot_date": snapshot_date,
                    },
                    {
                        "date": "2026-03-01",
                        "value": "6.7",
                        "series_id": "MORTGAGE30US",
                        "_meta_snapshot_date": snapshot_date,
                    },
                ]
            )
            bronze_df.write_parquet(bronze_partition / "part1.parquet")

            config = SilverDatasetConfig(
                source_system="fred",
                source_dataset="mortgage_rates",
                columns_drop=(),
                date_columns=("date",),
                unique_key_columns=("date", "series_id"),
            )

            silver_root = project_root / "data" / "silver"
            log_root = project_root / "data" / "logs" / "silver_runs"

            output_file = _run_dataset(
                dataset_config=config,
                project_root=project_root,
                bronze_root=project_root / "data" / "bronze",
                silver_root=silver_root,
                log_root=log_root,
                run_id="silver_20260310_000000",
                snapshot_date=snapshot_date,
            )

            self.assertIsNotNone(output_file)
            assert output_file is not None
            self.assertTrue(output_file.exists())
            result_df = pl.read_parquet(output_file)

            self.assertEqual(pl.Datetime, result_df.schema["date"])
            self.assertIn(result_df.schema["value"], {pl.Float64, pl.Int64})
            self.assertEqual("MORTGAGE30US", result_df.row(0, named=True)["series_id"])
            self.assertIn("_meta_snapshot_date", result_df.columns)

            log_files = list(log_root.glob("*.json"))
            self.assertEqual(1, len(log_files))
            payload = json.loads(log_files[0].read_text(encoding="utf-8"))
            self.assertEqual("SUCCESS", payload["status"])
            self.assertEqual(2, payload["validation_report"]["input_row_count"])
            self.assertEqual(1, payload["validation_report"]["duplicate_count_on_keys"])


class SilverConfigValidationTests(unittest.TestCase):
    def test_project_config_includes_county_datasets_with_expected_fields(self) -> None:
        config_path = ROOT / "config" / "silver_datasets.yaml"
        loaded = load_silver_config(config_path)
        by_dataset = {dataset.source_dataset: dataset for dataset in loaded}

        self.assertIn("county_market_tracker", by_dataset)
        self.assertIn("county_zhvi", by_dataset)
        self.assertIn("county_zori", by_dataset)
        self.assertIn("county_zori_nsa", by_dataset)

        redfin_county = by_dataset["county_market_tracker"]
        self.assertEqual("redfin", redfin_county.source_system)
        self.assertEqual("none", redfin_county.reshape.operation)
        self.assertIn("period_end", redfin_county.unique_key_columns)
        self.assertIn("is_seasonally_adjusted", redfin_county.unique_key_columns)

        zillow_county_zhvi = by_dataset["county_zhvi"]
        self.assertEqual("zillow", zillow_county_zhvi.source_system)
        self.assertEqual("melt", zillow_county_zhvi.reshape.operation)
        self.assertEqual("period_end", zillow_county_zhvi.reshape.var_name)
        self.assertEqual("zhvi", zillow_county_zhvi.reshape.value_name)

        zillow_county_zori = by_dataset["county_zori"]
        self.assertEqual("melt", zillow_county_zori.reshape.operation)
        self.assertEqual("zori", zillow_county_zori.reshape.value_name)

        zillow_county_zori_nsa = by_dataset["county_zori_nsa"]
        self.assertEqual("melt", zillow_county_zori_nsa.reshape.operation)
        self.assertEqual("zori", zillow_county_zori_nsa.reshape.value_name)
        self.assertEqual(
            r"^[0-9]{4}_[0-9]{2}_[0-9]{2}$",
            zillow_county_zori_nsa.reshape.value_vars_pattern,
        )

    def test_config_missing_required_field_has_actionable_error(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            config_path = Path(temp_dir) / "silver.yaml"
            payload = {
                "datasets": [
                    {
                        "source_system": "fred",
                    }
                ]
            }
            config_path.write_text(yaml.safe_dump(payload), encoding="utf-8")

            with self.assertRaisesRegex(
                ValueError,
                r"dataset\[0\] \(\<unknown\>\): missing required field 'source_dataset'",
            ):
                load_silver_config(config_path)

    def test_config_rejects_both_value_vars_and_value_vars_pattern(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            config_path = Path(temp_dir) / "silver.yaml"
            payload = {
                "datasets": [
                    {
                        "source_system": "zillow",
                        "source_dataset": "city_zori",
                        "reshape": {
                            "operation": "melt",
                            "id_vars": ["regionid"],
                            "value_vars": ["2015_01_31"],
                            "value_vars_pattern": "^[0-9]{4}_[0-9]{2}_[0-9]{2}$",
                        },
                    }
                ]
            }
            config_path.write_text(yaml.safe_dump(payload), encoding="utf-8")

            with self.assertRaisesRegex(
                ValueError,
                r"provide either 'reshape\.value_vars' or 'reshape\.value_vars_pattern', not both",
            ):
                load_silver_config(config_path)

    def test_melt_uses_value_vars_pattern_and_casts_var_name_date(self) -> None:
        dataframe = pl.DataFrame(
            [
                {
                    "regionid": 101,
                    "regionname": "A City",
                    "2015_01_31": "1000",
                    "2015_02_28": "1010",
                    "not_a_month_column": "ignore me",
                }
            ]
        )
        dataset_config = SilverDatasetConfig(
            source_system="zillow",
            source_dataset="city_zori",
            date_columns=("period_end",),
            unique_key_columns=("regionid", "period_end"),
            reshape=SilverReshapeConfig(
                operation="melt",
                id_vars=("regionid", "regionname"),
                value_vars_pattern=r"^[0-9]{4}_[0-9]{2}_[0-9]{2}$",
                var_name="period_end",
                value_name="zori",
            ),
        )

        transformed = run_silver_transforms(dataframe, dataset_config)

        self.assertEqual(2, transformed.height)
        self.assertCountEqual(
            transformed.get_column("period_end").dt.strftime("%Y-%m-%d").to_list(),
            ["2015-01-31", "2015-02-28"],
        )
        self.assertEqual(pl.Datetime, transformed.schema["period_end"])
        self.assertIn(transformed.schema["zori"], {pl.Float64, pl.Int64})
        self.assertNotIn("not_a_month_column", transformed.columns)


if __name__ == "__main__":
    unittest.main()
