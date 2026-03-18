from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml


@dataclass(frozen=True)
class GoldSourceRef:
    source_system: str
    source_dataset: str
    required_columns: tuple[str, ...]


@dataclass(frozen=True)
class GoldDatasetConfig:
    gold_dataset: str
    grain: str
    sources: tuple[GoldSourceRef, ...]
    atlanta_filters: dict[str, dict[str, str]]
    score_thresholds: dict[str, float] = field(default_factory=dict)
    unique_key_columns: tuple[str, ...] = ()
    required_non_null_columns: tuple[str, ...] = ()


def load_gold_config(config_path: Path) -> list[GoldDatasetConfig]:
    payload = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    datasets = payload.get("datasets", [])
    if not isinstance(datasets, list):
        raise ValueError("Invalid gold config: top-level 'datasets' must be a list.")

    validated: list[GoldDatasetConfig] = []
    for index, item in enumerate(datasets):
        validated.append(_validate_dataset_item(item, index))
    return validated


def _validate_dataset_item(item: object, index: int) -> GoldDatasetConfig:
    if not isinstance(item, dict):
        raise ValueError(f"Invalid gold config dataset[{index}]: expected a mapping/object.")
    dataset_name = item.get("gold_dataset", "<unknown>")

    required_fields = ("gold_dataset", "grain", "sources", "atlanta_filters")
    for field_name in required_fields:
        field_value = item.get(field_name)
        if field_value is None:
            raise ValueError(
                f"Invalid gold config dataset[{index}] ({dataset_name}): "
                f"missing required field '{field_name}'."
            )

    gold_dataset = _validate_non_empty_string(
        value=item.get("gold_dataset"),
        field_name="gold_dataset",
        index=index,
        dataset_name=dataset_name,
    )
    grain = _validate_non_empty_string(
        value=item.get("grain"),
        field_name="grain",
        index=index,
        dataset_name=dataset_name,
    )
    sources = _validate_sources(
        value=item.get("sources"),
        index=index,
        dataset_name=dataset_name,
    )
    atlanta_filters = _validate_atlanta_filters(
        value=item.get("atlanta_filters"),
        index=index,
        dataset_name=dataset_name,
    )
    raw_score_thresholds = item.get("score_thresholds")
    score_thresholds = (
        _validate_score_thresholds(
            value=raw_score_thresholds,
            index=index,
            dataset_name=dataset_name,
        )
        if raw_score_thresholds is not None
        else {}
    )
    unique_key_columns = _validate_string_list_optional(
        value=item.get("unique_key_columns"),
        field_name="unique_key_columns",
        index=index,
        dataset_name=dataset_name,
    )
    required_non_null_columns = _validate_string_list_optional(
        value=item.get("required_non_null_columns"),
        field_name="required_non_null_columns",
        index=index,
        dataset_name=dataset_name,
    )

    return GoldDatasetConfig(
        gold_dataset=gold_dataset,
        grain=grain,
        sources=tuple(sources),
        atlanta_filters=atlanta_filters,
        score_thresholds=score_thresholds,
        unique_key_columns=tuple(unique_key_columns),
        required_non_null_columns=tuple(required_non_null_columns),
    )


def _validate_non_empty_string(*, value: object, field_name: str, index: int, dataset_name: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(
            f"Invalid gold config dataset[{index}] ({dataset_name}): "
            f"'{field_name}' must be a non-empty string."
        )
    return value.strip()


def _validate_string_list(*, value: object, field_name: str, index: int, dataset_name: object) -> list[str]:
    if not isinstance(value, list):
        raise ValueError(
            f"Invalid gold config dataset[{index}] ({dataset_name}): "
            f"'{field_name}' must be a list of strings."
        )
    cleaned: list[str] = []
    for raw in value:
        if not isinstance(raw, str) or not raw.strip():
            raise ValueError(
                f"Invalid gold config dataset[{index}] ({dataset_name}): "
                f"'{field_name}' must only contain non-empty strings."
            )
        cleaned.append(raw.strip())
    return cleaned


def _validate_string_list_optional(*, value: object, field_name: str, index: int, dataset_name: object) -> list[str]:
    if value is None:
        return []
    return _validate_string_list(
        value=value,
        field_name=field_name,
        index=index,
        dataset_name=dataset_name,
    )


def _validate_sources(*, value: object, index: int, dataset_name: object) -> list[GoldSourceRef]:
    if not isinstance(value, list):
        raise ValueError(
            f"Invalid gold config dataset[{index}] ({dataset_name}): "
            "'sources' must be a list of mappings."
        )

    validated: list[GoldSourceRef] = []
    for source_index, source_item in enumerate(value):
        if not isinstance(source_item, dict):
            raise ValueError(
                f"Invalid gold config dataset[{index}] ({dataset_name}): "
                f"sources[{source_index}] must be a mapping/object."
            )

        required_source_fields = ("source_system", "source_dataset", "required_columns")
        for field_name in required_source_fields:
            if source_item.get(field_name) is None:
                raise ValueError(
                    f"Invalid gold config dataset[{index}] ({dataset_name}): "
                    f"sources[{source_index}] missing required field '{field_name}'."
                )

        source_system = _validate_non_empty_string(
            value=source_item.get("source_system"),
            field_name=f"sources[{source_index}].source_system",
            index=index,
            dataset_name=dataset_name,
        )
        source_dataset = _validate_non_empty_string(
            value=source_item.get("source_dataset"),
            field_name=f"sources[{source_index}].source_dataset",
            index=index,
            dataset_name=dataset_name,
        )
        required_columns = _validate_string_list(
            value=source_item.get("required_columns"),
            field_name=f"sources[{source_index}].required_columns",
            index=index,
            dataset_name=dataset_name,
        )
        validated.append(
            GoldSourceRef(
                source_system=source_system,
                source_dataset=source_dataset,
                required_columns=tuple(required_columns),
            )
        )

    return validated


def _validate_atlanta_filters(*, value: object, index: int, dataset_name: object) -> dict[str, dict[str, str]]:
    if not isinstance(value, dict):
        raise ValueError(
            f"Invalid gold config dataset[{index}] ({dataset_name}): "
            "'atlanta_filters' must be an object/mapping."
        )

    validated: dict[str, dict[str, str]] = {}
    for filter_group, filter_mapping in value.items():
        if not isinstance(filter_group, str) or not filter_group.strip():
            raise ValueError(
                f"Invalid gold config dataset[{index}] ({dataset_name}): "
                "'atlanta_filters' keys must be non-empty strings."
            )
        if not isinstance(filter_mapping, dict):
            raise ValueError(
                f"Invalid gold config dataset[{index}] ({dataset_name}): "
                f"atlanta_filters.{filter_group} must be an object/mapping."
            )

        normalized_mapping: dict[str, str] = {}
        for field_name, field_value in filter_mapping.items():
            if not isinstance(field_name, str) or not field_name.strip():
                raise ValueError(
                    f"Invalid gold config dataset[{index}] ({dataset_name}): "
                    f"atlanta_filters.{filter_group} has an invalid field name."
                )
            if not isinstance(field_value, str) or not field_value.strip():
                raise ValueError(
                    f"Invalid gold config dataset[{index}] ({dataset_name}): "
                    f"atlanta_filters.{filter_group}.{field_name} must be a non-empty string."
                )
            normalized_mapping[field_name.strip()] = field_value.strip()

        validated[filter_group.strip()] = normalized_mapping

    return validated


def _validate_score_thresholds(*, value: object, index: int, dataset_name: object) -> dict[str, float]:
    if not isinstance(value, dict):
        raise ValueError(
            f"Invalid gold config dataset[{index}] ({dataset_name}): "
            "'score_thresholds' must be an object/mapping."
        )

    validated: dict[str, float] = {}
    for threshold_name, threshold_value in value.items():
        if not isinstance(threshold_name, str) or not threshold_name.strip():
            raise ValueError(
                f"Invalid gold config dataset[{index}] ({dataset_name}): "
                "'score_thresholds' keys must be non-empty strings."
            )
        if isinstance(threshold_value, bool) or not isinstance(threshold_value, (int, float)):
            raise ValueError(
                f"Invalid gold config dataset[{index}] ({dataset_name}): "
                f"score_thresholds.{threshold_name} must be numeric."
            )
        validated[threshold_name.strip()] = float(threshold_value)

    return validated
