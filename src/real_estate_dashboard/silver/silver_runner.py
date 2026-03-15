from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path

from .bronze_reader import read_bronze_partition
from .config_loader import SilverDatasetConfig, load_silver_config
from .logging_utils import write_silver_run_log
from .transforms import run_silver_transforms
from .validation import build_validation_report
from .writers import (
    build_partition_path,
    build_staging_partition_path,
    cleanup_partition,
    prepare_staging_partition,
    promote_staging_partition,
    write_parquet,
)


def get_project_root() -> Path:
    return Path(__file__).resolve().parents[3]


def get_default_config_path() -> Path:
    return get_project_root() / "config" / "silver_datasets.yaml"


def validate_snapshot_date(snapshot_date: str) -> str:
    try:
        parsed = datetime.strptime(snapshot_date, "%Y-%m-%d")
    except ValueError as exc:
        raise ValueError("snapshot_date must be in YYYY-MM-DD format.") from exc
    if parsed.strftime("%Y-%m-%d") != snapshot_date:
        raise ValueError("snapshot_date must be in YYYY-MM-DD format.")
    return snapshot_date


def _snapshot_date_arg(snapshot_date: str) -> str:
    try:
        return validate_snapshot_date(snapshot_date)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def run_silver_pipeline(
    snapshot_date: str,
    config_path: Path | None = None,
    dataset_filter: str | None = None,
) -> list[Path]:
    snapshot_date = validate_snapshot_date(snapshot_date)
    project_root = get_project_root()
    bronze_root = project_root / "data" / "bronze"
    silver_root = project_root / "data" / "silver"
    log_root = project_root / "data" / "logs" / "silver_runs"
    resolved_config_path = config_path or get_default_config_path()

    dataset_configs = load_silver_config(resolved_config_path)
    if dataset_filter:
        dataset_configs = [config for config in dataset_configs if config.source_dataset == dataset_filter]
        if not dataset_configs:
            raise ValueError(f"Dataset not found in config: {dataset_filter}")

    run_started_at = datetime.now(timezone.utc)
    run_id = run_started_at.strftime("silver_%Y%m%d_%H%M%S")

    written_paths: list[Path] = []
    for dataset_config in dataset_configs:
        path = _run_dataset(
            dataset_config=dataset_config,
            project_root=project_root,
            bronze_root=bronze_root,
            silver_root=silver_root,
            log_root=log_root,
            run_id=run_id,
            snapshot_date=snapshot_date,
        )
        if path is not None:
            written_paths.append(path)

    return written_paths


def _write_dataset_run_log(
    *,
    log_root: Path,
    run_id: str,
    dataset_config: SilverDatasetConfig,
    started_at: datetime,
    ended_at: datetime,
    status: str,
    bronze_input_path: Path,
    silver_output_path: Path,
    validation_report: dict | None,
    error_message: str | None,
) -> None:
    write_silver_run_log(
        log_root,
        {
            "run_id": run_id,
            "source_system": dataset_config.source_system,
            "source_dataset": dataset_config.source_dataset,
            "start_time": started_at.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "end_time": ended_at.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "status": status,
            "bronze_input_path": bronze_input_path.as_posix(),
            "silver_output_path": silver_output_path.as_posix(),
            "validation_report": validation_report,
            "error_message": error_message,
        },
    )


def _print_skip_message(dataset_config: SilverDatasetConfig, snapshot_date: str, partition_path: Path) -> None:
    print(
        "Silver data already exists, skipping run for "
        f"{dataset_config.source_system}/{dataset_config.source_dataset} "
        f"snapshot_date={snapshot_date}: {partition_path}"
    )


def _run_dataset(
    *,
    dataset_config: SilverDatasetConfig,
    project_root: Path,
    bronze_root: Path,
    silver_root: Path,
    log_root: Path,
    run_id: str,
    snapshot_date: str,
) -> Path | None:
    started_at = datetime.now(timezone.utc)
    bronze_partition_path = (
        bronze_root / dataset_config.source_system / dataset_config.source_dataset / f"snapshot_date={snapshot_date}"
    )
    if not bronze_partition_path.is_dir():
        raise FileNotFoundError(f"Bronze partition not found: {bronze_partition_path}")

    partition_path = build_partition_path(
        silver_root,
        source_system=dataset_config.source_system,
        source_dataset=dataset_config.source_dataset,
        snapshot_date=snapshot_date,
    )
    if partition_path.exists():
        if not partition_path.is_dir():
            raise NotADirectoryError(f"Expected silver partition directory, got file: {partition_path}")
        ended_at = datetime.now(timezone.utc)
        _print_skip_message(dataset_config, snapshot_date, partition_path)
        _write_dataset_run_log(
            log_root=log_root,
            run_id=run_id,
            dataset_config=dataset_config,
            started_at=started_at,
            ended_at=ended_at,
            status="SKIPPED",
            bronze_input_path=bronze_partition_path,
            silver_output_path=partition_path,
            validation_report=None,
            error_message=None,
        )
        return None

    staging_partition_path = build_staging_partition_path(partition_path, run_id)
    prepare_staging_partition(staging_partition_path)

    try:
        bronze_dataframe = read_bronze_partition(bronze_partition_path)
        silver_dataframe = run_silver_transforms(bronze_dataframe, dataset_config)
        validation_report = build_validation_report(
            input_dataframe=bronze_dataframe,
            output_dataframe=silver_dataframe,
            unique_key_columns=dataset_config.unique_key_columns,
        )
        output_file = staging_partition_path / f"{dataset_config.source_dataset}.parquet"
        write_parquet(silver_dataframe, output_file)
    except Exception as exc:
        cleanup_partition(staging_partition_path)
        ended_at = datetime.now(timezone.utc)
        _write_dataset_run_log(
            log_root=log_root,
            run_id=run_id,
            dataset_config=dataset_config,
            started_at=started_at,
            ended_at=ended_at,
            status="FAILED",
            bronze_input_path=bronze_partition_path,
            silver_output_path=partition_path,
            validation_report=None,
            error_message=str(exc),
        )
        raise

    try:
        promote_staging_partition(staging_partition_path, partition_path)
    except FileExistsError:
        cleanup_partition(staging_partition_path)
        ended_at = datetime.now(timezone.utc)
        _print_skip_message(dataset_config, snapshot_date, partition_path)
        _write_dataset_run_log(
            log_root=log_root,
            run_id=run_id,
            dataset_config=dataset_config,
            started_at=started_at,
            ended_at=ended_at,
            status="SKIPPED",
            bronze_input_path=bronze_partition_path,
            silver_output_path=partition_path,
            validation_report=None,
            error_message="Silver partition was created during run; skipped publish.",
        )
        return None

    ended_at = datetime.now(timezone.utc)
    _write_dataset_run_log(
        log_root=log_root,
        run_id=run_id,
        dataset_config=dataset_config,
        started_at=started_at,
        ended_at=ended_at,
        status="SUCCESS",
        bronze_input_path=bronze_partition_path,
        silver_output_path=partition_path,
        validation_report=validation_report,
        error_message=None,
    )
    return partition_path / f"{dataset_config.source_dataset}.parquet"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--dataset", type=str, default=None)
    parser.add_argument("--snapshot-date", type=_snapshot_date_arg, required=True)
    args = parser.parse_args()

    for output_path in run_silver_pipeline(
        snapshot_date=args.snapshot_date,
        config_path=args.config,
        dataset_filter=args.dataset,
    ):
        print(output_path)


if __name__ == "__main__":
    main()
