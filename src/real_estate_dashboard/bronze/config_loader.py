from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

ALLOWED_FILE_FORMATS = {"csv", "tsv", "json"}


@dataclass(frozen=True)
class BronzeDatasetConfig:
    source_system: str
    source_dataset: str
    file_format: str
    raw_dir: str
    file_pattern: str
    json_record_path: str | None = None


def load_bronze_config(config_path: Path) -> list[BronzeDatasetConfig]:
    payload = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    datasets = payload.get("datasets", [])
    if not isinstance(datasets, list):
        raise ValueError("Invalid bronze config: top-level 'datasets' must be a list.")

    validated: list[BronzeDatasetConfig] = []
    for index, item in enumerate(datasets):
        validated.append(_validate_dataset_item(item, index))
    return validated


def _validate_dataset_item(item: object, index: int) -> BronzeDatasetConfig:
    if not isinstance(item, dict):
        raise ValueError(f"Invalid bronze config dataset[{index}]: expected a mapping/object.")
    dataset_name = item.get("source_dataset", "<unknown>")
    required_fields = ("source_system", "source_dataset", "file_format", "raw_dir", "file_pattern")
    for field_name in required_fields:
        field_value = item.get(field_name)
        if not isinstance(field_value, str) or not field_value.strip():
            raise ValueError(
                f"Invalid bronze config dataset[{index}] ({dataset_name}): "
                f"missing required field '{field_name}'."
            )

    file_format = item["file_format"].strip().lower()
    if file_format not in ALLOWED_FILE_FORMATS:
        allowed_values = ", ".join(sorted(ALLOWED_FILE_FORMATS))
        raise ValueError(
            f"Invalid bronze config dataset[{index}] ({dataset_name}): "
            f"unsupported file_format '{file_format}'. Allowed values: {allowed_values}."
        )

    json_record_path = item.get("json_record_path")
    if json_record_path is not None and (not isinstance(json_record_path, str) or not json_record_path.strip()):
        raise ValueError(
            f"Invalid bronze config dataset[{index}] ({dataset_name}): "
            "json_record_path must be a non-empty string when provided."
        )

    if file_format != "json" and json_record_path:
        raise ValueError(
            f"Invalid bronze config dataset[{index}] ({dataset_name}): "
            "json_record_path is only valid when file_format is 'json'."
        )

    return BronzeDatasetConfig(
        source_system=item["source_system"].strip(),
        source_dataset=item["source_dataset"].strip(),
        file_format=file_format,
        raw_dir=item["raw_dir"].strip(),
        file_pattern=item["file_pattern"].strip(),
        json_record_path=json_record_path.strip() if isinstance(json_record_path, str) else None,
    )
