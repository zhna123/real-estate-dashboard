from __future__ import annotations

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

from real_estate_dashboard.bronze.bronze_runner import _run_dataset, validate_snapshot_date
from real_estate_dashboard.bronze.config_loader import BronzeDatasetConfig, load_bronze_config
from real_estate_dashboard.bronze.metadata import append_metadata_columns
from real_estate_dashboard.bronze.readers import read_raw_file
from real_estate_dashboard.bronze.writers import build_partition_path


class BronzePipelineEdgeCaseTests(unittest.TestCase):
    def test_partial_failure_does_not_publish_and_is_rerunnable(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            project_root = Path(temp_dir)
            snapshot_date = "2026-03-10"
            config = BronzeDatasetConfig(
                source_system="fred",
                source_dataset="mortgage_rates",
                file_format="csv",
                raw_dir="data/raw/fred/mortgage_rates",
                file_pattern="*.csv",
            )
            raw_partition = project_root / config.raw_dir / f"snapshot_date={snapshot_date}"
            raw_partition.mkdir(parents=True, exist_ok=True)
            (raw_partition / "part1.csv").write_text("value\n1\n", encoding="utf-8")
            (raw_partition / "part2.csv").write_text("value\n2\n", encoding="utf-8")

            bronze_root = project_root / "data" / "bronze"
            log_root = project_root / "data" / "logs" / "bronze_runs"
            partition_path = build_partition_path(
                bronze_root,
                source_system=config.source_system,
                source_dataset=config.source_dataset,
                snapshot_date=snapshot_date,
            )

            call_count = {"n": 0}

            def flaky_write_parquet(dataframe: pl.DataFrame, output_path: Path) -> Path:
                call_count["n"] += 1
                output_path.parent.mkdir(parents=True, exist_ok=True)
                output_path.write_text("partial", encoding="utf-8")
                if call_count["n"] == 2:
                    raise RuntimeError("simulated parquet failure")
                return output_path

            with mock.patch(
                "real_estate_dashboard.bronze.bronze_runner.write_parquet",
                side_effect=flaky_write_parquet,
            ):
                with self.assertRaisesRegex(RuntimeError, "simulated parquet failure"):
                    _run_dataset(
                        dataset_config=config,
                        project_root=project_root,
                        bronze_root=bronze_root,
                        log_root=log_root,
                        ingestion_timestamp="2026-03-10T00:00:00Z",
                        run_id="bronze_20260310_000000",
                        snapshot_date=snapshot_date,
                    )

            self.assertFalse(partition_path.exists(), "failed run should not publish final partition")
            self.assertEqual(
                [],
                list(partition_path.parent.glob(f"{partition_path.name}__staging__*")),
                "failed run should clean staging partition",
            )

            def success_write_parquet(dataframe: pl.DataFrame, output_path: Path) -> Path:
                output_path.parent.mkdir(parents=True, exist_ok=True)
                output_path.write_text("ok", encoding="utf-8")
                return output_path

            with mock.patch(
                "real_estate_dashboard.bronze.bronze_runner.write_parquet",
                side_effect=success_write_parquet,
            ):
                written_paths = _run_dataset(
                    dataset_config=config,
                    project_root=project_root,
                    bronze_root=bronze_root,
                    log_root=log_root,
                    ingestion_timestamp="2026-03-10T00:00:00Z",
                    run_id="bronze_20260310_000001",
                    snapshot_date=snapshot_date,
                )

            self.assertEqual(2, len(written_paths))
            self.assertTrue(partition_path.exists())
            for path in written_paths:
                self.assertTrue(path.exists())

    def test_file_exists_error_during_write_is_failed_not_skipped(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            project_root = Path(temp_dir)
            snapshot_date = "2026-03-10"
            config = BronzeDatasetConfig(
                source_system="fred",
                source_dataset="mortgage_rates",
                file_format="csv",
                raw_dir="data/raw/fred/mortgage_rates",
                file_pattern="*.csv",
            )
            raw_partition = project_root / config.raw_dir / f"snapshot_date={snapshot_date}"
            raw_partition.mkdir(parents=True, exist_ok=True)
            (raw_partition / "part1.csv").write_text("value\n1\n", encoding="utf-8")

            bronze_root = project_root / "data" / "bronze"
            log_root = project_root / "data" / "logs" / "bronze_runs"
            partition_path = build_partition_path(
                bronze_root,
                source_system=config.source_system,
                source_dataset=config.source_dataset,
                snapshot_date=snapshot_date,
            )

            with mock.patch(
                "real_estate_dashboard.bronze.bronze_runner.write_parquet",
                side_effect=FileExistsError("simulated file exists"),
            ):
                with self.assertRaisesRegex(FileExistsError, "simulated file exists"):
                    _run_dataset(
                        dataset_config=config,
                        project_root=project_root,
                        bronze_root=bronze_root,
                        log_root=log_root,
                        ingestion_timestamp="2026-03-10T00:00:00Z",
                        run_id="bronze_20260310_000002",
                        snapshot_date=snapshot_date,
                    )

            self.assertFalse(partition_path.exists(), "failed run should not publish final partition")
            log_files = list(log_root.glob("*.json"))
            self.assertEqual(1, len(log_files))
            log_payload = json.loads(log_files[0].read_text(encoding="utf-8"))
            self.assertEqual("FAILED", log_payload["status"])


class MetadataEdgeCaseTests(unittest.TestCase):
    def test_metadata_columns_never_overwrite_existing(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            project_root = Path(temp_dir)
            raw_file_path = project_root / "data" / "raw" / "fred" / "mortgage_rates" / "a.csv"
            raw_file_path.parent.mkdir(parents=True, exist_ok=True)
            raw_file_path.write_text("value\n1\n", encoding="utf-8")

            dataframe = pl.DataFrame([{"_meta_source_system": "from_source", "value": "1"}])
            config = BronzeDatasetConfig(
                source_system="fred",
                source_dataset="mortgage_rates",
                file_format="csv",
                raw_dir="data/raw/fred/mortgage_rates",
                file_pattern="*.csv",
            )

            result = append_metadata_columns(
                dataframe,
                dataset_config=config,
                file_path=raw_file_path,
                project_root=project_root,
                ingestion_timestamp="2026-03-10T00:00:00Z",
                run_id="bronze_20260310_000001",
                snapshot_date="2026-03-10",
            )

            first_row = result.row(0, named=True)
            self.assertEqual("from_source", first_row["_meta_source_system"])
            self.assertIn("_meta_source_system_2", result.columns)
            self.assertEqual("fred", first_row["_meta_source_system_2"])


class ConfigValidationTests(unittest.TestCase):
    def test_config_missing_field_has_actionable_error(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            config_path = Path(temp_dir) / "bronze.yaml"
            payload = {
                "datasets": [
                    {
                        "source_system": "fred",
                        "source_dataset": "mortgage_rates",
                        "file_format": "json",
                        "raw_dir": "data/raw/fred/mortgage_rates",
                    }
                ]
            }
            config_path.write_text(yaml.safe_dump(payload), encoding="utf-8")

            with self.assertRaisesRegex(
                ValueError,
                r"dataset\[0\] \(mortgage_rates\): missing required field 'file_pattern'",
            ):
                load_bronze_config(config_path)

    def test_config_invalid_file_format_has_allowed_values(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            config_path = Path(temp_dir) / "bronze.yaml"
            payload = {
                "datasets": [
                    {
                        "source_system": "fred",
                        "source_dataset": "mortgage_rates",
                        "file_format": "xml",
                        "raw_dir": "data/raw/fred/mortgage_rates",
                        "file_pattern": "*.xml",
                    }
                ]
            }
            config_path.write_text(yaml.safe_dump(payload), encoding="utf-8")

            with self.assertRaisesRegex(
                ValueError,
                r"dataset\[0\] \(mortgage_rates\): unsupported file_format 'xml'.*csv, json, tsv",
            ):
                load_bronze_config(config_path)


class JsonRecordPathTests(unittest.TestCase):
    def test_json_record_path_success_and_error(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            file_path = Path(temp_dir) / "raw.json"
            file_path.write_text(
                '{"outer": {"observations": [{"x": "1"}, {"x": "2"}]}}',
                encoding="utf-8",
            )

            ok_config = BronzeDatasetConfig(
                source_system="fred",
                source_dataset="hpi",
                file_format="json",
                raw_dir="unused",
                file_pattern="*.json",
                json_record_path="outer.observations",
            )
            dataframe = read_raw_file(file_path, ok_config)
            self.assertEqual(2, dataframe.height)
            self.assertListEqual(["1", "2"], dataframe.get_column("x").to_list())

            bad_config = BronzeDatasetConfig(
                source_system="fred",
                source_dataset="hpi",
                file_format="json",
                raw_dir="unused",
                file_pattern="*.json",
                json_record_path="outer.missing",
            )
            with self.assertRaisesRegex(ValueError, r"JSON record path not found: outer\.missing"):
                read_raw_file(file_path, bad_config)


class SnapshotDateValidationTests(unittest.TestCase):
    def test_validate_snapshot_date(self) -> None:
        self.assertEqual("2026-03-10", validate_snapshot_date("2026-03-10"))
        with self.assertRaisesRegex(ValueError, r"YYYY-MM-DD"):
            validate_snapshot_date("2026/03/10")


if __name__ == "__main__":
    unittest.main()
