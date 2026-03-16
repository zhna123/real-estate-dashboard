from __future__ import annotations

from pathlib import Path

import polars as pl


def read_bronze_partition(partition_path: Path) -> pl.DataFrame:
    parquet_files = sorted(path for path in partition_path.glob("*.parquet") if path.is_file())
    if not parquet_files:
        raise FileNotFoundError(f"No parquet files found in bronze partition: {partition_path}")
    parts = [pl.read_parquet(path) for path in parquet_files]
    return pl.concat(parts, how="vertical_relaxed")
