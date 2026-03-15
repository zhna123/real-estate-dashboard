from __future__ import annotations

from pathlib import Path

import pandas as pd


def read_bronze_partition(partition_path: Path) -> pd.DataFrame:
    parquet_files = sorted(path for path in partition_path.glob("*.parquet") if path.is_file())
    if not parquet_files:
        raise FileNotFoundError(f"No parquet files found in bronze partition: {partition_path}")
    parts = [pd.read_parquet(path) for path in parquet_files]
    return pd.concat(parts, ignore_index=True)
