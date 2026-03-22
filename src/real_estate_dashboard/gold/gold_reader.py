from __future__ import annotations

from pathlib import Path

import polars as pl

from .config_loader import GoldDatasetConfig, GoldSourceRef


def build_gold_input_key(source_ref: GoldSourceRef) -> str:
    return f"{source_ref.source_system}.{source_ref.source_dataset}"


def build_gold_partition_path(
    gold_root: Path,
    *,
    source_dataset: str,
    snapshot_date: str,
) -> Path:
    return gold_root / source_dataset / f"snapshot_date={snapshot_date}"


def read_gold_partition(
    gold_root: Path,
    *,
    source_ref: GoldSourceRef,
    snapshot_date: str,
) -> pl.DataFrame:
    partition_path = build_gold_partition_path(
        gold_root,
        source_dataset=source_ref.source_dataset,
        snapshot_date=snapshot_date,
    )
    if not partition_path.is_dir():
        raise FileNotFoundError(f"Gold partition not found: {partition_path}")

    partition_file_path = partition_path / f"{source_ref.source_dataset}.parquet"
    if not partition_file_path.is_file():
        raise FileNotFoundError(f"Gold partition file not found: {partition_file_path}")

    dataframe = pl.read_parquet(partition_file_path)
    missing_columns = [column for column in source_ref.required_columns if column not in dataframe.columns]
    if missing_columns:
        raise ValueError(
            "Gold input is missing required columns for "
            f"{source_ref.source_dataset}: {missing_columns}"
        )
    return dataframe


def build_required_gold_input_paths(
    gold_root: Path,
    *,
    dataset_config: GoldDatasetConfig,
    snapshot_date: str,
) -> dict[str, Path]:
    return {
        build_gold_input_key(source_ref): build_gold_partition_path(
            gold_root,
            source_dataset=source_ref.source_dataset,
            snapshot_date=snapshot_date,
        )
        / f"{source_ref.source_dataset}.parquet"
        for source_ref in dataset_config.sources
        if source_ref.source_system == "gold"
    }


def read_required_gold_inputs(
    gold_root: Path,
    *,
    dataset_config: GoldDatasetConfig,
    snapshot_date: str,
) -> dict[str, pl.DataFrame]:
    inputs: dict[str, pl.DataFrame] = {}
    for source_ref in dataset_config.sources:
        if source_ref.source_system != "gold":
            continue
        source_key = build_gold_input_key(source_ref)
        inputs[source_key] = read_gold_partition(
            gold_root,
            source_ref=source_ref,
            snapshot_date=snapshot_date,
        )
    return inputs
