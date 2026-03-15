from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd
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
            bronze_df = pd.DataFrame(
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
            bronze_df.to_parquet(bronze_partition / "part1.parquet", index=False)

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
            result_df = pd.read_parquet(output_file)

            self.assertTrue(pd.api.types.is_datetime64_any_dtype(result_df["date"]))
            self.assertTrue(pd.api.types.is_numeric_dtype(result_df["value"]))
            self.assertEqual("MORTGAGE30US", result_df.loc[0, "series_id"])
            self.assertIn("_meta_snapshot_date", result_df.columns)

            log_files = list(log_root.glob("*.json"))
            self.assertEqual(1, len(log_files))
            payload = json.loads(log_files[0].read_text(encoding="utf-8"))
            self.assertEqual("SUCCESS", payload["status"])
            self.assertEqual(2, payload["validation_report"]["input_row_count"])
            self.assertEqual(1, payload["validation_report"]["duplicate_count_on_keys"])


class SilverConfigValidationTests(unittest.TestCase):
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
        dataframe = pd.DataFrame(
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

        self.assertEqual(2, len(transformed))
        self.assertCountEqual(
            transformed["period_end"].dt.strftime("%Y-%m-%d").tolist(),
            ["2015-01-31", "2015-02-28"],
        )
        self.assertTrue(pd.api.types.is_datetime64_any_dtype(transformed["period_end"]))
        self.assertTrue(pd.api.types.is_numeric_dtype(transformed["zori"]))
        self.assertNotIn("not_a_month_column", transformed.columns)


if __name__ == "__main__":
    unittest.main()
