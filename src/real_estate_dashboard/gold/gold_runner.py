from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path

from .config_loader import GoldDatasetConfig, load_gold_config
from .gold_reader import build_required_gold_input_paths, read_required_gold_inputs
from .logging_utils import write_gold_run_log
from .silver_reader import build_required_silver_input_paths, read_required_silver_inputs
from .transforms import run_gold_transforms
from .validation import build_validation_report
from .writers import (
    build_partition_path,
    build_staging_partition_path,
    cleanup_partition,
    prepare_staging_partition,
    promote_staging_partition,
    write_parquet,
)

DEFAULT_UNIQUE_KEY_COLUMNS = ("month_end",)
DEFAULT_REQUIRED_NON_NULL_COLUMNS = ("month_end",)


def get_project_root() -> Path:
    return Path(__file__).resolve().parents[3]


def get_default_config_path() -> Path:
    return get_project_root() / "config" / "gold_datasets.yaml"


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


def run_gold_pipeline(
    snapshot_date: str,
    config_path: Path | None = None,
    dataset_filter: str | None = None,
) -> list[Path]:
    snapshot_date = validate_snapshot_date(snapshot_date)
    project_root = get_project_root()
    silver_root = project_root / "data" / "silver"
    gold_root = project_root / "data" / "gold"
    log_root = project_root / "data" / "logs" / "gold_runs"
    resolved_config_path = config_path or get_default_config_path()

    dataset_configs = load_gold_config(resolved_config_path)
    if dataset_filter:
        dataset_configs = [config for config in dataset_configs if config.gold_dataset == dataset_filter]
        if not dataset_configs:
            raise ValueError(f"Dataset not found in config: {dataset_filter}")

    run_started_at = datetime.now(timezone.utc)
    run_id = run_started_at.strftime("gold_%Y%m%d_%H%M%S")

    written_paths: list[Path] = []
    for dataset_config in dataset_configs:
        path = _run_dataset(
            dataset_config=dataset_config,
            silver_root=silver_root,
            gold_root=gold_root,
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
    dataset_config: GoldDatasetConfig,
    started_at: datetime,
    ended_at: datetime,
    status: str,
    silver_input_paths: dict[str, Path],
    gold_output_path: Path,
    validation_report: dict | None,
    error_message: str | None,
) -> None:
    write_gold_run_log(
        log_root,
        {
            "run_id": run_id,
            "gold_dataset": dataset_config.gold_dataset,
            "start_time": started_at.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "end_time": ended_at.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "status": status,
            "silver_input_paths": {
                key: path.as_posix() for key, path in silver_input_paths.items()
            },
            "gold_output_path": gold_output_path.as_posix(),
            "validation_report": validation_report,
            "error_message": error_message,
        },
    )


def _print_skip_message(dataset_config: GoldDatasetConfig, snapshot_date: str, partition_path: Path) -> None:
    print(
        "Gold data already exists, skipping run for "
        f"{dataset_config.gold_dataset} "
        f"snapshot_date={snapshot_date}: {partition_path}"
    )


def _run_dataset(
    *,
    dataset_config: GoldDatasetConfig,
    silver_root: Path,
    gold_root: Path,
    log_root: Path,
    run_id: str,
    snapshot_date: str,
) -> Path | None:
    started_at = datetime.now(timezone.utc)
    silver_dataset_config = _with_source_systems(
        dataset_config,
        include_source_systems={"redfin", "zillow", "fred"},
    )
    gold_dataset_config = _with_source_systems(
        dataset_config,
        include_source_systems={"gold"},
    )

    silver_input_paths = build_required_silver_input_paths(
        silver_root,
        dataset_config=silver_dataset_config,
        snapshot_date=snapshot_date,
    )
    gold_input_paths = build_required_gold_input_paths(
        gold_root,
        dataset_config=gold_dataset_config,
        snapshot_date=snapshot_date,
    )
    input_paths = {**silver_input_paths, **gold_input_paths}

    partition_path = build_partition_path(
        gold_root,
        gold_dataset=dataset_config.gold_dataset,
        snapshot_date=snapshot_date,
    )
    if partition_path.exists():
        if not partition_path.is_dir():
            raise NotADirectoryError(f"Expected gold partition directory, got file: {partition_path}")
        ended_at = datetime.now(timezone.utc)
        _print_skip_message(dataset_config, snapshot_date, partition_path)
        _write_dataset_run_log(
            log_root=log_root,
            run_id=run_id,
            dataset_config=dataset_config,
            started_at=started_at,
            ended_at=ended_at,
            status="SKIPPED",
            silver_input_paths=input_paths,
            gold_output_path=partition_path,
            validation_report=None,
            error_message=None,
        )
        return None

    staging_partition_path = build_staging_partition_path(partition_path, run_id)
    prepare_staging_partition(staging_partition_path)

    try:
        silver_inputs = read_required_silver_inputs(
            silver_root,
            dataset_config=silver_dataset_config,
            snapshot_date=snapshot_date,
        )
        gold_inputs = read_required_gold_inputs(
            gold_root,
            dataset_config=gold_dataset_config,
            snapshot_date=snapshot_date,
        )
        if gold_dataset_config.sources and not gold_inputs:
            raise ValueError(
                f"No gold dependency inputs resolved for dataset '{dataset_config.gold_dataset}'."
            )
        all_inputs = {**silver_inputs, **gold_inputs}
        gold_dataframe = run_gold_transforms(all_inputs, dataset_config)
        unique_key_columns = dataset_config.unique_key_columns or DEFAULT_UNIQUE_KEY_COLUMNS
        required_non_null_columns = dataset_config.required_non_null_columns or DEFAULT_REQUIRED_NON_NULL_COLUMNS
        validation_report = build_validation_report(
            output_dataframe=gold_dataframe,
            unique_key_columns=unique_key_columns,
            required_non_null_columns=required_non_null_columns,
        )
        if validation_report["duplicate_count_on_keys"] > 0:
            raise ValueError("Gold validation failed: duplicate rows detected on unique key columns.")
        if validation_report["required_non_null_failures"]:
            raise ValueError(
                "Gold validation failed: required non-null columns contain nulls or are missing."
            )
        output_file = staging_partition_path / f"{dataset_config.gold_dataset}.parquet"
        write_parquet(gold_dataframe, output_file)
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
            silver_input_paths=input_paths,
            gold_output_path=partition_path,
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
            silver_input_paths=input_paths,
            gold_output_path=partition_path,
            validation_report=None,
            error_message="Gold partition was created during run; skipped publish.",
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
        silver_input_paths=input_paths,
        gold_output_path=partition_path,
        validation_report=validation_report,
        error_message=None,
    )
    return partition_path / f"{dataset_config.gold_dataset}.parquet"


def _with_source_systems(
    dataset_config: GoldDatasetConfig,
    *,
    include_source_systems: set[str],
) -> GoldDatasetConfig:
    return GoldDatasetConfig(
        gold_dataset=dataset_config.gold_dataset,
        grain=dataset_config.grain,
        sources=tuple(
            source_ref
            for source_ref in dataset_config.sources
            if source_ref.source_system in include_source_systems
        ),
        atlanta_filters=dataset_config.atlanta_filters,
        score_thresholds=dataset_config.score_thresholds,
        unique_key_columns=dataset_config.unique_key_columns,
        required_non_null_columns=dataset_config.required_non_null_columns,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--dataset", type=str, default=None)
    parser.add_argument("--snapshot-date", type=_snapshot_date_arg, required=True)
    args = parser.parse_args()

    for output_path in run_gold_pipeline(
        snapshot_date=args.snapshot_date,
        config_path=args.config,
        dataset_filter=args.dataset,
    ):
        print(output_path)


if __name__ == "__main__":
    main()
