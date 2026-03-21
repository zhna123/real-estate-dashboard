from __future__ import annotations

import datetime as dt
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import polars as pl

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from real_estate_dashboard.gold.config_loader import GoldDatasetConfig, GoldSourceRef
from real_estate_dashboard.gold.gold_runner import _run_dataset


def _dataset_config() -> GoldDatasetConfig:
    return GoldDatasetConfig(
        gold_dataset="gold_atl_market_overview_monthly",
        grain="month_end",
        sources=(
            GoldSourceRef(
                source_system="redfin",
                source_dataset="metro_market_tracker",
                required_columns=("period_end",),
            ),
        ),
        atlanta_filters={
            "redfin_metro_market_tracker": {
                "region": "Atlanta, GA metro area",
                "property_type": "All Residential",
                "is_seasonally_adjusted": "true",
            }
        },
        unique_key_columns=("month_end",),
        required_non_null_columns=("month_end", "market_name", "market_code", "mortgage_rate_monthly_avg"),
    )


class GoldPipelineTests(unittest.TestCase):
    def test_run_dataset_writes_output_and_success_log(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            project_root = Path(temp_dir)
            config = _dataset_config()
            snapshot_date = "2026-03-10"
            output_df = pl.DataFrame(
                {
                    "month_end": [dt.datetime(2025, 1, 31)],
                    "market_name": ["Atlanta Metro"],
                    "market_code": ["12060"],
                    "mortgage_rate_monthly_avg": [6.1],
                }
            )

            with mock.patch(
                "real_estate_dashboard.gold.gold_runner.read_required_silver_inputs",
                return_value={},
            ), mock.patch(
                "real_estate_dashboard.gold.gold_runner.run_gold_transforms",
                return_value=output_df,
            ):
                output_file = _run_dataset(
                    dataset_config=config,
                    silver_root=project_root / "data" / "silver",
                    gold_root=project_root / "data" / "gold",
                    log_root=project_root / "data" / "logs" / "gold_runs",
                    run_id="gold_20260310_000000",
                    snapshot_date=snapshot_date,
                )

            self.assertIsNotNone(output_file)
            assert output_file is not None
            self.assertTrue(output_file.exists())
            log_files = list((project_root / "data" / "logs" / "gold_runs").glob("*.json"))
            self.assertEqual(1, len(log_files))
            log_payload = json.loads(log_files[0].read_text(encoding="utf-8"))
            self.assertEqual("SUCCESS", log_payload["status"])
            self.assertIn("validation_report", log_payload)
            self.assertEqual(0, log_payload["validation_report"]["duplicate_count_on_keys"])

    def test_existing_partition_causes_skipped_status(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            project_root = Path(temp_dir)
            config = _dataset_config()
            snapshot_date = "2026-03-10"

            partition_path = (
                project_root
                / "data"
                / "gold"
                / config.gold_dataset
                / f"snapshot_date={snapshot_date}"
            )
            partition_path.mkdir(parents=True, exist_ok=True)

            result = _run_dataset(
                dataset_config=config,
                silver_root=project_root / "data" / "silver",
                gold_root=project_root / "data" / "gold",
                log_root=project_root / "data" / "logs" / "gold_runs",
                run_id="gold_20260310_000001",
                snapshot_date=snapshot_date,
            )

            self.assertIsNone(result)
            log_files = list((project_root / "data" / "logs" / "gold_runs").glob("*.json"))
            self.assertEqual(1, len(log_files))
            log_payload = json.loads(log_files[0].read_text(encoding="utf-8"))
            self.assertEqual("SKIPPED", log_payload["status"])
            self.assertIsNone(log_payload["validation_report"])

    def test_transform_exception_results_failed_and_staging_cleanup(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            project_root = Path(temp_dir)
            config = _dataset_config()
            snapshot_date = "2026-03-10"
            partition_path = (
                project_root
                / "data"
                / "gold"
                / config.gold_dataset
                / f"snapshot_date={snapshot_date}"
            )

            with mock.patch(
                "real_estate_dashboard.gold.gold_runner.read_required_silver_inputs",
                return_value={},
            ), mock.patch(
                "real_estate_dashboard.gold.gold_runner.run_gold_transforms",
                side_effect=RuntimeError("simulated transform failure"),
            ):
                with self.assertRaisesRegex(RuntimeError, "simulated transform failure"):
                    _run_dataset(
                        dataset_config=config,
                        silver_root=project_root / "data" / "silver",
                        gold_root=project_root / "data" / "gold",
                        log_root=project_root / "data" / "logs" / "gold_runs",
                        run_id="gold_20260310_000002",
                        snapshot_date=snapshot_date,
                    )

            self.assertFalse(partition_path.exists())
            self.assertEqual([], list(partition_path.parent.glob(f"{partition_path.name}__staging__*")))
            log_files = list((project_root / "data" / "logs" / "gold_runs").glob("*.json"))
            self.assertEqual(1, len(log_files))
            log_payload = json.loads(log_files[0].read_text(encoding="utf-8"))
            self.assertEqual("FAILED", log_payload["status"])

    def test_validation_catches_duplicate_month_end_rows(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            project_root = Path(temp_dir)
            config = _dataset_config()
            snapshot_date = "2026-03-10"
            duplicate_df = pl.DataFrame(
                {
                    "month_end": [dt.datetime(2025, 1, 31), dt.datetime(2025, 1, 31)],
                    "market_name": ["Atlanta Metro", "Atlanta Metro"],
                    "market_code": ["12060", "12060"],
                    "mortgage_rate_monthly_avg": [6.0, 6.1],
                }
            )
            partition_path = (
                project_root
                / "data"
                / "gold"
                / config.gold_dataset
                / f"snapshot_date={snapshot_date}"
            )

            with mock.patch(
                "real_estate_dashboard.gold.gold_runner.read_required_silver_inputs",
                return_value={},
            ), mock.patch(
                "real_estate_dashboard.gold.gold_runner.run_gold_transforms",
                return_value=duplicate_df,
            ):
                with self.assertRaisesRegex(ValueError, "duplicate rows detected"):
                    _run_dataset(
                        dataset_config=config,
                        silver_root=project_root / "data" / "silver",
                        gold_root=project_root / "data" / "gold",
                        log_root=project_root / "data" / "logs" / "gold_runs",
                        run_id="gold_20260310_000003",
                        snapshot_date=snapshot_date,
                    )

            self.assertFalse(partition_path.exists())
            self.assertEqual([], list(partition_path.parent.glob(f"{partition_path.name}__staging__*")))
            log_files = list((project_root / "data" / "logs" / "gold_runs").glob("*.json"))
            self.assertEqual(1, len(log_files))
            log_payload = json.loads(log_files[0].read_text(encoding="utf-8"))
            self.assertEqual("FAILED", log_payload["status"])
            self.assertIn("duplicate rows detected", log_payload["error_message"])


if __name__ == "__main__":
    unittest.main()
