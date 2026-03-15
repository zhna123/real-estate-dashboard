from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re

import yaml

ALLOWED_RESHAPE_OPERATIONS = {"none", "melt"}


@dataclass(frozen=True)
class SilverReshapeConfig:
    operation: str = "none"
    id_vars: tuple[str, ...] = ()
    value_vars: tuple[str, ...] = ()
    value_vars_pattern: str | None = None
    var_name: str = "variable"
    value_name: str = "value"


@dataclass(frozen=True)
class SilverDatasetConfig:
    source_system: str
    source_dataset: str
    columns_drop: tuple[str, ...] = ()
    date_columns: tuple[str, ...] = ()
    unique_key_columns: tuple[str, ...] = ()
    reshape: SilverReshapeConfig = SilverReshapeConfig()


def load_silver_config(config_path: Path) -> list[SilverDatasetConfig]:
    payload = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    datasets = payload.get("datasets", [])
    if not isinstance(datasets, list):
        raise ValueError("Invalid silver config: top-level 'datasets' must be a list.")

    validated: list[SilverDatasetConfig] = []
    for index, item in enumerate(datasets):
        validated.append(_validate_dataset_item(item, index))
    return validated


def _validate_dataset_item(item: object, index: int) -> SilverDatasetConfig:
    if not isinstance(item, dict):
        raise ValueError(f"Invalid silver config dataset[{index}]: expected a mapping/object.")
    dataset_name = item.get("source_dataset", "<unknown>")
    required_fields = ("source_system", "source_dataset")
    for field_name in required_fields:
        field_value = item.get(field_name)
        if not isinstance(field_value, str) or not field_value.strip():
            raise ValueError(
                f"Invalid silver config dataset[{index}] ({dataset_name}): "
                f"missing required field '{field_name}'."
            )

    columns_drop = _validate_string_list(
        value=item.get("columns_drop"),
        field_name="columns_drop",
        index=index,
        dataset_name=dataset_name,
    )
    date_columns = _validate_string_list(
        value=item.get("date_columns"),
        field_name="date_columns",
        index=index,
        dataset_name=dataset_name,
    )
    unique_key_columns = _validate_string_list(
        value=item.get("unique_key_columns"),
        field_name="unique_key_columns",
        index=index,
        dataset_name=dataset_name,
    )
    reshape = _validate_reshape(
        value=item.get("reshape"),
        index=index,
        dataset_name=dataset_name,
    )

    return SilverDatasetConfig(
        source_system=item["source_system"].strip(),
        source_dataset=item["source_dataset"].strip(),
        columns_drop=tuple(columns_drop),
        date_columns=tuple(date_columns),
        unique_key_columns=tuple(unique_key_columns),
        reshape=reshape,
    )


def _validate_string_list(*, value: object, field_name: str, index: int, dataset_name: object) -> list[str]:
    if value is None:
        return []
    if not isinstance(value, list):
        raise ValueError(
            f"Invalid silver config dataset[{index}] ({dataset_name}): "
            f"'{field_name}' must be a list of strings."
        )
    cleaned: list[str] = []
    for raw in value:
        if not isinstance(raw, str) or not raw.strip():
            raise ValueError(
                f"Invalid silver config dataset[{index}] ({dataset_name}): "
                f"'{field_name}' must only contain non-empty strings."
            )
        cleaned.append(raw.strip())
    return cleaned


def _validate_reshape(*, value: object, index: int, dataset_name: object) -> SilverReshapeConfig:
    if value is None:
        return SilverReshapeConfig()
    if not isinstance(value, dict):
        raise ValueError(
            f"Invalid silver config dataset[{index}] ({dataset_name}): 'reshape' must be an object/mapping."
        )

    operation = value.get("operation", "none")
    if not isinstance(operation, str):
        raise ValueError(
            f"Invalid silver config dataset[{index}] ({dataset_name}): 'reshape.operation' must be a string."
        )
    operation = operation.strip().lower()
    if operation not in ALLOWED_RESHAPE_OPERATIONS:
        allowed = ", ".join(sorted(ALLOWED_RESHAPE_OPERATIONS))
        raise ValueError(
            f"Invalid silver config dataset[{index}] ({dataset_name}): unsupported reshape operation "
            f"'{operation}'. Allowed values: {allowed}."
        )

    id_vars = tuple(
        _validate_string_list(
            value=value.get("id_vars"),
            field_name="reshape.id_vars",
            index=index,
            dataset_name=dataset_name,
        )
    )
    value_vars = tuple(
        _validate_string_list(
            value=value.get("value_vars"),
            field_name="reshape.value_vars",
            index=index,
            dataset_name=dataset_name,
        )
    )
    value_vars_pattern_raw = value.get("value_vars_pattern")
    value_vars_pattern: str | None
    if value_vars_pattern_raw is None:
        value_vars_pattern = None
    elif not isinstance(value_vars_pattern_raw, str) or not value_vars_pattern_raw.strip():
        raise ValueError(
            f"Invalid silver config dataset[{index}] ({dataset_name}): "
            "'reshape.value_vars_pattern' must be a non-empty string."
        )
    else:
        value_vars_pattern = value_vars_pattern_raw.strip()
        try:
            re.compile(value_vars_pattern)
        except re.error as exc:
            raise ValueError(
                f"Invalid silver config dataset[{index}] ({dataset_name}): "
                f"'reshape.value_vars_pattern' is not a valid regex: {exc}"
            ) from exc

    if value_vars and value_vars_pattern is not None:
        raise ValueError(
            f"Invalid silver config dataset[{index}] ({dataset_name}): "
            "provide either 'reshape.value_vars' or 'reshape.value_vars_pattern', not both."
        )
    if operation == "melt" and not value_vars and value_vars_pattern is None:
        raise ValueError(
            f"Invalid silver config dataset[{index}] ({dataset_name}): "
            "reshape.operation=melt requires 'reshape.value_vars' or 'reshape.value_vars_pattern'."
        )
    var_name = value.get("var_name", "variable")
    value_name = value.get("value_name", "value")
    if not isinstance(var_name, str) or not var_name.strip():
        raise ValueError(
            f"Invalid silver config dataset[{index}] ({dataset_name}): 'reshape.var_name' must be non-empty."
        )
    if not isinstance(value_name, str) or not value_name.strip():
        raise ValueError(
            f"Invalid silver config dataset[{index}] ({dataset_name}): 'reshape.value_name' must be non-empty."
        )

    return SilverReshapeConfig(
        operation=operation,
        id_vars=id_vars,
        value_vars=value_vars,
        value_vars_pattern=value_vars_pattern,
        var_name=var_name.strip(),
        value_name=value_name.strip(),
    )
