from __future__ import annotations

import datetime as dt
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import polars as pl
import yaml

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from real_estate_dashboard.gold.config_loader import GoldDatasetConfig, GoldSourceRef, load_gold_config
from real_estate_dashboard.gold.gold_runner import _run_dataset, run_gold_pipeline


class GoldConfigValidationTests(unittest.TestCase):
    def test_config_missing_required_field_has_actionable_error(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            config_path = Path(temp_dir) / "gold.yaml"
            payload = {
                "datasets": [
                    {
                        "grain": "month_end",
                        "sources": [],
                        "atlanta_filters": {},
                        "score_thresholds": {},
                    }
                ]
            }
            config_path.write_text(yaml.safe_dump(payload), encoding="utf-8")

            with self.assertRaisesRegex(
                ValueError,
                r"dataset\[0\] \(<unknown>\): missing required field 'gold_dataset'",
            ):
                load_gold_config(config_path)

    def test_config_rejects_bad_sources_type(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            config_path = Path(temp_dir) / "gold.yaml"
            payload = {
                "datasets": [
                    {
                        "gold_dataset": "gold_atl_market_overview_monthly",
                        "grain": "month_end",
                        "sources": "redfin.metro_market_tracker",
                        "atlanta_filters": {},
                        "score_thresholds": {},
                    }
                ]
            }
            config_path.write_text(yaml.safe_dump(payload), encoding="utf-8")

            with self.assertRaisesRegex(ValueError, r"'sources' must be a list of mappings"):
                load_gold_config(config_path)

    def test_config_missing_source_required_field(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            config_path = Path(temp_dir) / "gold.yaml"
            payload = {
                "datasets": [
                    {
                        "gold_dataset": "gold_atl_market_overview_monthly",
                        "grain": "month_end",
                        "sources": [
                            {
                                "source_system": "redfin",
                                "required_columns": ["period_end"],
                            }
                        ],
                        "atlanta_filters": {},
                        "score_thresholds": {},
                    }
                ]
            }
            config_path.write_text(yaml.safe_dump(payload), encoding="utf-8")

            with self.assertRaisesRegex(
                ValueError,
                r"sources\[0\] missing required field 'source_dataset'",
            ):
                load_gold_config(config_path)


class GoldRunnerBehaviorTests(unittest.TestCase):
    def _build_dataset_config(self) -> GoldDatasetConfig:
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
        )

    def test_run_dataset_skips_existing_partition_and_logs(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            project_root = Path(temp_dir)
            snapshot_date = "2026-03-10"
            dataset_config = self._build_dataset_config()

            partition_path = (
                project_root
                / "data"
                / "gold"
                / dataset_config.gold_dataset
                / f"snapshot_date={snapshot_date}"
            )
            partition_path.mkdir(parents=True, exist_ok=True)

            result = _run_dataset(
                dataset_config=dataset_config,
                silver_root=project_root / "data" / "silver",
                gold_root=project_root / "data" / "gold",
                log_root=project_root / "data" / "logs" / "gold_runs",
                run_id="gold_20260310_000000",
                snapshot_date=snapshot_date,
            )

            self.assertIsNone(result)
            log_files = list((project_root / "data" / "logs" / "gold_runs").glob("*.json"))
            self.assertEqual(1, len(log_files))
            payload = json.loads(log_files[0].read_text(encoding="utf-8"))
            self.assertEqual("SKIPPED", payload["status"])
            self.assertIn("silver_input_paths", payload)
            self.assertIn("gold_output_path", payload)

    def test_run_dataset_failed_transform_logs_failed(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            project_root = Path(temp_dir)
            snapshot_date = "2026-03-10"
            dataset_config = self._build_dataset_config()
            log_root = project_root / "data" / "logs" / "gold_runs"

            with mock.patch(
                "real_estate_dashboard.gold.gold_runner.read_required_silver_inputs",
                return_value={},
            ), mock.patch(
                "real_estate_dashboard.gold.gold_runner.run_gold_transforms",
                side_effect=RuntimeError("simulated transform failure"),
            ):
                with self.assertRaisesRegex(RuntimeError, "simulated transform failure"):
                    _run_dataset(
                        dataset_config=dataset_config,
                        silver_root=project_root / "data" / "silver",
                        gold_root=project_root / "data" / "gold",
                        log_root=log_root,
                        run_id="gold_20260310_000001",
                        snapshot_date=snapshot_date,
                    )

            log_files = list(log_root.glob("*.json"))
            self.assertEqual(1, len(log_files))
            payload = json.loads(log_files[0].read_text(encoding="utf-8"))
            self.assertEqual("FAILED", payload["status"])
            self.assertEqual("simulated transform failure", payload["error_message"])

    def test_run_gold_pipeline_dataset_filter_accepts_nsa_dataset(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            config_path = Path(temp_dir) / "gold.yaml"
            payload = {
                "datasets": [
                    {
                        "gold_dataset": "gold_atl_market_overview_monthly",
                        "grain": "month_end",
                        "sources": [
                            {
                                "source_system": "redfin",
                                "source_dataset": "metro_market_tracker",
                                "required_columns": ["period_end"],
                            }
                        ],
                        "atlanta_filters": {"redfin_metro_market_tracker": {"region": "Atlanta, GA metro area"}},
                        "score_thresholds": {"inventory_yoy_high": 0.1},
                    },
                    {
                        "gold_dataset": "gold_atl_market_overview_monthly_nsa",
                        "grain": "month_end",
                        "sources": [
                            {
                                "source_system": "redfin",
                                "source_dataset": "metro_market_tracker",
                                "required_columns": ["period_end"],
                            }
                        ],
                        "atlanta_filters": {"redfin_metro_market_tracker": {"region": "Atlanta, GA metro area"}},
                        "score_thresholds": {"inventory_yoy_high": 0.1},
                    },
                ]
            }
            config_path.write_text(yaml.safe_dump(payload), encoding="utf-8")

            with mock.patch(
                "real_estate_dashboard.gold.gold_runner._run_dataset",
                return_value=None,
            ) as run_dataset_mock:
                run_gold_pipeline(
                    snapshot_date="2026-03-10",
                    config_path=config_path,
                    dataset_filter="gold_atl_market_overview_monthly_nsa",
                )

            self.assertEqual(1, run_dataset_mock.call_count)
            called_dataset = run_dataset_mock.call_args.kwargs["dataset_config"]
            self.assertEqual("gold_atl_market_overview_monthly_nsa", called_dataset.gold_dataset)

    def test_run_dataset_with_nsa_config_writes_nsa_partition(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            project_root = Path(temp_dir)
            snapshot_date = "2026-03-10"
            dataset_config = GoldDatasetConfig(
                gold_dataset="gold_atl_market_overview_monthly_nsa",
                grain="month_end",
                sources=(
                    GoldSourceRef("redfin", "metro_market_tracker", ("period_end",)),
                    GoldSourceRef("zillow", "metro_zhvi", ("period_end",)),
                    GoldSourceRef("zillow", "metro_zori_nsa", ("period_end",)),
                    GoldSourceRef("fred", "mortgage_rates", ("date",)),
                ),
                atlanta_filters={"redfin_metro_market_tracker": {"region": "Atlanta, GA metro area"}},
                unique_key_columns=("month_end",),
                required_non_null_columns=("month_end", "market_name", "market_code", "mortgage_rate_monthly_avg"),
            )
            output_df = {
                "month_end": [dt.datetime(2025, 1, 31)],
                "market_name": ["Atlanta Metro"],
                "market_code": ["12060"],
                "mortgage_rate_monthly_avg": [6.25],
            }

            with mock.patch(
                "real_estate_dashboard.gold.gold_runner.read_required_silver_inputs",
                return_value={},
            ), mock.patch(
                "real_estate_dashboard.gold.gold_runner.run_gold_transforms",
                return_value=pl.DataFrame(output_df),
            ):
                output_file = _run_dataset(
                    dataset_config=dataset_config,
                    silver_root=project_root / "data" / "silver",
                    gold_root=project_root / "data" / "gold",
                    log_root=project_root / "data" / "logs" / "gold_runs",
                    run_id="gold_20260310_000099",
                    snapshot_date=snapshot_date,
                )

            self.assertIsNotNone(output_file)
            assert output_file is not None
            self.assertIn("gold_atl_market_overview_monthly_nsa", output_file.as_posix())


if __name__ == "__main__":
    unittest.main()
