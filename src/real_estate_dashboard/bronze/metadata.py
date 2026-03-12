from __future__ import annotations

import re
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from .config_loader import BronzeDatasetConfig

METADATA_PREFIX = "_meta_"


def normalize_column_names(columns: list[str]) -> list[str]:
    normalized: list[str] = []
    seen: dict[str, int] = {}

    for column in columns:
        candidate = re.sub(r"[^a-z0-9]+", "_", column.strip().lower())
        candidate = re.sub(r"_+", "_", candidate).strip("_") or "column"

        count = seen.get(candidate, 0)
        seen[candidate] = count + 1
        normalized.append(candidate if count == 0 else f"{candidate}_{count + 1}")

    return normalized


def apply_column_normalization(dataframe: pd.DataFrame) -> pd.DataFrame:
    normalized = dataframe.copy()
    normalized.columns = normalize_column_names([str(column) for column in dataframe.columns])
    return normalized


def append_metadata_columns(
    dataframe: pd.DataFrame,
    *,
    dataset_config: BronzeDatasetConfig,
    file_path: Path,
    project_root: Path,
    ingestion_timestamp: str,
    run_id: str,
    snapshot_date: str,
) -> pd.DataFrame:
    enriched = dataframe.copy()
    raw_relative_path = file_path.relative_to(project_root).as_posix()
    file_last_modified = datetime.fromtimestamp(file_path.stat().st_mtime, tz=timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%SZ"
    )
    metadata_values = {
        "source_system": dataset_config.source_system,
        "source_dataset": dataset_config.source_dataset,
        "source_file_name": file_path.name,
        "source_file_path": raw_relative_path,
        "ingestion_timestamp": ingestion_timestamp,
        "run_id": run_id,
        "file_last_modified": file_last_modified,
        "snapshot_date": snapshot_date,
    }
    metadata_columns = _build_non_conflicting_metadata_columns(
        existing_columns=[str(column) for column in enriched.columns],
        metadata_values=metadata_values,
    )
    for column_name, column_value in metadata_columns.items():
        enriched[column_name] = column_value
    return enriched


def _build_non_conflicting_metadata_columns(
    *,
    existing_columns: list[str],
    metadata_values: dict[str, str],
) -> dict[str, str]:
    resolved: dict[str, str] = {}
    occupied = set(existing_columns)
    for field_name, field_value in metadata_values.items():
        candidate = f"{METADATA_PREFIX}{field_name}"
        resolved_name = _resolve_unique_column_name(candidate, occupied)
        occupied.add(resolved_name)
        resolved[resolved_name] = field_value
    return resolved


def _resolve_unique_column_name(candidate: str, occupied: set[str]) -> str:
    if candidate not in occupied:
        return candidate
    suffix = 2
    while f"{candidate}_{suffix}" in occupied:
        suffix += 1
    return f"{candidate}_{suffix}"
