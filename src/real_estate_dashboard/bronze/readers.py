from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import polars as pl

from .config_loader import BronzeDatasetConfig


def read_raw_file(file_path: Path, dataset_config: BronzeDatasetConfig) -> pl.DataFrame:
    if dataset_config.file_format == "csv":
        return _read_delimited_file(file_path, separator=",")
    if dataset_config.file_format == "tsv":
        return _read_delimited_file(file_path, separator="\t")
    if dataset_config.file_format == "json":
        return _read_json_file(file_path, dataset_config.json_record_path)
    raise ValueError(f"Unsupported file format: {dataset_config.file_format}")


def _read_delimited_file(file_path: Path, *, separator: str) -> pl.DataFrame:
    dataframe = pl.read_csv(
        file_path,
        separator=separator,
        infer_schema=False,
        null_values=[],
    )
    return dataframe.with_columns(pl.all().cast(pl.Utf8, strict=False).fill_null(""))


def _read_json_file(file_path: Path, record_path: str | None) -> pl.DataFrame:
    payload = json.loads(file_path.read_text(encoding="utf-8"))

    if record_path:
        records = _resolve_record_path(payload, record_path)
        return _records_to_dataframe(records)

    if isinstance(payload, list):
        return _records_to_dataframe(payload)

    if isinstance(payload, dict):
        list_keys = [key for key, value in payload.items() if isinstance(value, list)]
        if len(list_keys) == 1:
            return _records_to_dataframe(payload[list_keys[0]])
        return pl.DataFrame([_serialize_nested_values(payload)])

    return pl.DataFrame([{"value": _serialize_value(payload)}])


def _resolve_record_path(payload: Any, record_path: str) -> Any:
    current = payload
    for part in record_path.split("."):
        if not isinstance(current, dict) or part not in current:
            raise ValueError(f"JSON record path not found: {record_path}")
        current = current[part]
    return current


def _records_to_dataframe(records: Any) -> pl.DataFrame:
    if not isinstance(records, list):
        raise ValueError("JSON record path must resolve to a list of row-level records")

    normalized_records: list[dict[str, Any]] = []
    for record in records:
        if isinstance(record, dict):
            normalized_records.append(_serialize_nested_values(record))
        else:
            normalized_records.append({"value": _serialize_value(record)})
    return pl.DataFrame(normalized_records)


def _serialize_nested_values(record: dict[str, Any]) -> dict[str, Any]:
    return {key: _serialize_value(value) for key, value in record.items()}


def _serialize_value(value: Any) -> Any:
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    return value
