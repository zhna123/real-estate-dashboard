from __future__ import annotations

import shutil
from pathlib import Path

import pandas as pd


def build_partition_path(
    silver_root: Path,
    *,
    source_system: str,
    source_dataset: str,
    snapshot_date: str,
) -> Path:
    return silver_root / source_system / source_dataset / f"snapshot_date={snapshot_date}"


def build_staging_partition_path(partition_path: Path, run_id: str) -> Path:
    return partition_path.parent / f"{partition_path.name}__staging__{run_id}"


def prepare_staging_partition(staging_partition_path: Path) -> None:
    if staging_partition_path.exists():
        shutil.rmtree(staging_partition_path)
    staging_partition_path.mkdir(parents=True, exist_ok=True)


def promote_staging_partition(staging_partition_path: Path, partition_path: Path) -> None:
    partition_path.parent.mkdir(parents=True, exist_ok=True)
    if partition_path.exists():
        raise FileExistsError(f"Silver partition already exists: {partition_path}")
    staging_partition_path.rename(partition_path)


def cleanup_partition(partition_path: Path) -> None:
    if partition_path.exists():
        shutil.rmtree(partition_path)


def write_parquet(dataframe: pd.DataFrame, output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    dataframe.to_parquet(output_path, index=False)
    return output_path
