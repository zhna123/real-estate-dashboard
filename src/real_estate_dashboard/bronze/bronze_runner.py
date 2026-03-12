from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path

from .config_loader import BronzeDatasetConfig, load_bronze_config
from .logging_utils import write_bronze_run_log
from .metadata import append_metadata_columns, apply_column_normalization
from .readers import read_raw_file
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
    return get_project_root() / "config" / "bronze_datasets.yaml"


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


def run_bronze_pipeline(
    snapshot_date: str,
    config_path: Path | None = None,
    dataset_filter: str | None = None,
) -> list[Path]:
    snapshot_date = validate_snapshot_date(snapshot_date)
    project_root = get_project_root()
    bronze_root = project_root / "data" / "bronze"
    log_root = project_root / "data" / "logs" / "bronze_runs"
    resolved_config_path = config_path or get_default_config_path()

    dataset_configs = load_bronze_config(resolved_config_path)
    if dataset_filter:
        dataset_configs = [config for config in dataset_configs if config.source_dataset == dataset_filter]
        if not dataset_configs:
            raise ValueError(f"Dataset not found in config: {dataset_filter}")

    run_started_at = datetime.now(timezone.utc)
    ingestion_timestamp = run_started_at.strftime("%Y-%m-%dT%H:%M:%SZ")
    run_id = run_started_at.strftime("bronze_%Y%m%d_%H%M%S")

    written_paths: list[Path] = []
    for dataset_config in dataset_configs:
        written_paths.extend(
            _run_dataset(
                dataset_config=dataset_config,
                project_root=project_root,
                bronze_root=bronze_root,
                log_root=log_root,
                ingestion_timestamp=ingestion_timestamp,
                run_id=run_id,
                snapshot_date=snapshot_date,
            )
        )

    return written_paths


def _write_dataset_run_log(
    *,
    log_root: Path,
    run_id: str,
    dataset_config: BronzeDatasetConfig,
    started_at: datetime,
    ended_at: datetime,
    status: str,
    raw_file_count: int,
    rows_read: int,
    rows_written: int,
    partition_path: Path,
    error_message: str | None,
) -> None:
    write_bronze_run_log(
        log_root,
        {
            "run_id": run_id,
            "source_system": dataset_config.source_system,
            "source_dataset": dataset_config.source_dataset,
            "start_time": started_at.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "end_time": ended_at.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "status": status,
            "raw_file_count": raw_file_count,
            "rows_read": rows_read,
            "rows_written": rows_written,
            "bronze_output_path": partition_path.as_posix(),
            "error_message": error_message,
        },
    )


def _print_skip_message(dataset_config: BronzeDatasetConfig, snapshot_date: str, partition_path: Path) -> None:
    print(
        "Bronze data already exists, skipping run for "
        f"{dataset_config.source_system}/{dataset_config.source_dataset} "
        f"snapshot_date={snapshot_date}: {partition_path}"
    )


def _run_dataset(
    *,
    dataset_config: BronzeDatasetConfig,
    project_root: Path,
    bronze_root: Path,
    log_root: Path,
    ingestion_timestamp: str,
    run_id: str,
    snapshot_date: str,
) -> list[Path]:
    started_at = datetime.now(timezone.utc)
    raw_partition_dir = project_root / dataset_config.raw_dir / f"snapshot_date={snapshot_date}"
    partition_path = build_partition_path(
        bronze_root,
        source_system=dataset_config.source_system,
        source_dataset=dataset_config.source_dataset,
        snapshot_date=snapshot_date,
    )
    if partition_path.exists():
        if not partition_path.is_dir():
            raise NotADirectoryError(f"Expected bronze partition directory, got file: {partition_path}")
        ended_at = datetime.now(timezone.utc)
        _print_skip_message(dataset_config, snapshot_date, partition_path)
        _write_dataset_run_log(
            log_root=log_root,
            run_id=run_id,
            dataset_config=dataset_config,
            started_at=started_at,
            ended_at=ended_at,
            status="SKIPPED",
            raw_file_count=0,
            rows_read=0,
            rows_written=0,
            partition_path=partition_path,
            error_message=None,
        )
        return []

    raw_files = [
        path
        for path in sorted(raw_partition_dir.glob(dataset_config.file_pattern))
        if _is_ingestable_raw_file(path)
    ]
    if not raw_files:
        raise FileNotFoundError(
            f"No raw files matched for {dataset_config.source_system}/{dataset_config.source_dataset} "
            f"under {raw_partition_dir} with pattern {dataset_config.file_pattern}"
        )

    rows_read = 0
    rows_written = 0
    written_file_names: list[str] = []
    staging_partition_path = build_staging_partition_path(partition_path, run_id)
    prepare_staging_partition(staging_partition_path)

    try:
        for raw_file in raw_files:
            dataframe = read_raw_file(raw_file, dataset_config)
            rows_read += len(dataframe)

            dataframe = apply_column_normalization(dataframe)
            dataframe = append_metadata_columns(
                dataframe,
                dataset_config=dataset_config,
                file_path=raw_file,
                project_root=project_root,
                ingestion_timestamp=ingestion_timestamp,
                run_id=run_id,
                snapshot_date=snapshot_date,
            )

            output_file_name = f"{raw_file.stem}.parquet"
            output_file = staging_partition_path / output_file_name
            write_parquet(dataframe, output_file)
            written_file_names.append(output_file_name)
            rows_written += len(dataframe)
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
            raw_file_count=len(raw_files),
            rows_read=rows_read,
            rows_written=rows_written,
            partition_path=partition_path,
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
            raw_file_count=len(raw_files),
            rows_read=rows_read,
            rows_written=0,
            partition_path=partition_path,
            error_message="Bronze partition was created during run; skipped publish.",
        )
        return []

    written_paths = [partition_path / file_name for file_name in written_file_names]
    ended_at = datetime.now(timezone.utc)
    _write_dataset_run_log(
        log_root=log_root,
        run_id=run_id,
        dataset_config=dataset_config,
        started_at=started_at,
        ended_at=ended_at,
        status="SUCCESS",
        raw_file_count=len(raw_files),
        rows_read=rows_read,
        rows_written=rows_written,
        partition_path=partition_path,
        error_message=None,
    )
    return written_paths


def _is_ingestable_raw_file(file_path: Path) -> bool:
    name = file_path.name.lower()
    if name.endswith(".meta.json"):
        return False
    return file_path.is_file()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--dataset", type=str, default=None)
    parser.add_argument("--snapshot-date", type=_snapshot_date_arg, required=True)
    args = parser.parse_args()

    for output_path in run_bronze_pipeline(
        snapshot_date=args.snapshot_date,
        config_path=args.config,
        dataset_filter=args.dataset,
    ):
        print(output_path)


if __name__ == "__main__":
    main()
