from __future__ import annotations

import re

import pandas as pd

from .config_loader import SilverDatasetConfig, SilverReshapeConfig


def run_silver_transforms(dataframe: pd.DataFrame, dataset_config: SilverDatasetConfig) -> pd.DataFrame:
    transformed = dataframe
    transformed = drop_columns(transformed, dataset_config.columns_drop)
    transformed = reshape_dataframe(transformed, dataset_config)
    transformed = cast_columns(
        transformed,
        date_columns=dataset_config.date_columns,
    )
    transformed = standardize_strings(transformed)
    transformed = ensure_snapshot_lineage(transformed)
    return transformed


def drop_columns(dataframe: pd.DataFrame, columns_drop: tuple[str, ...]) -> pd.DataFrame:
    if not columns_drop:
        return dataframe
    missing = [column for column in columns_drop if column not in dataframe.columns]
    if missing:
        raise ValueError(f"columns_drop includes missing columns: {missing}")
    return dataframe.drop(columns=list(columns_drop))


def reshape_dataframe(dataframe: pd.DataFrame, dataset_config: SilverDatasetConfig) -> pd.DataFrame:
    reshape = dataset_config.reshape
    if reshape.operation == "none":
        return dataframe
    if reshape.operation == "melt":
        _require_columns(dataframe, reshape.id_vars, "reshape.id_vars")
        value_vars = _resolve_melt_value_vars(dataframe, reshape)
        return dataframe.melt(
            id_vars=list(reshape.id_vars),
            value_vars=value_vars,
            var_name=reshape.var_name,
            value_name=reshape.value_name,
        )
    raise ValueError(f"Unsupported reshape operation: {reshape.operation}")


def cast_columns(
    dataframe: pd.DataFrame,
    *,
    date_columns: tuple[str, ...],
) -> pd.DataFrame:
    casted = dataframe
    _require_columns(casted, date_columns, "date_columns")

    for column in date_columns:
        casted[column] = _parse_datetime_column(casted[column])

    for column in casted.columns:
        if column in date_columns:
            continue
        series = casted[column]
        if not (pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series)):
            continue

        normalized = series.map(lambda value: value.strip() if isinstance(value, str) else value)
        normalized = normalized.mask(normalized.map(lambda value: isinstance(value, str) and value == ""))
        normalized = normalized.map(
            lambda value: value.replace(",", "") if isinstance(value, str) else value
        )

        non_null_mask = normalized.notna()
        if non_null_mask.sum() == 0:
            continue

        numeric_candidate = pd.to_numeric(normalized, errors="coerce")
        parse_rate = numeric_candidate[non_null_mask].notna().mean()
        if parse_rate >= 0.9:
            casted[column] = numeric_candidate
    return casted


def standardize_strings(dataframe: pd.DataFrame) -> pd.DataFrame:
    standardized = dataframe
    for column in standardized.columns:
        values = standardized[column]
        if not (pd.api.types.is_object_dtype(values) or pd.api.types.is_string_dtype(values)):
            continue
        # Keep nulls and existing non-string values unchanged.
        standardized[column] = values.map(
            lambda value: " ".join(value.strip().split()) if isinstance(value, str) else value
        )
    return standardized


def ensure_snapshot_lineage(dataframe: pd.DataFrame) -> pd.DataFrame:
    if "_meta_snapshot_date" not in dataframe.columns and "snapshot_date" in dataframe.columns:
        dataframe["_meta_snapshot_date"] = dataframe["snapshot_date"]
    return dataframe


def _require_columns(dataframe: pd.DataFrame, columns: tuple[str, ...], field_name: str) -> None:
    if not columns:
        return
    missing = [column for column in columns if column not in dataframe.columns]
    if missing:
        raise ValueError(f"{field_name} includes missing columns: {missing}")


def _resolve_melt_value_vars(dataframe: pd.DataFrame, reshape: SilverReshapeConfig) -> list[str]:
    if reshape.value_vars:
        _require_columns(dataframe, reshape.value_vars, "reshape.value_vars")
        return list(reshape.value_vars)

    if reshape.value_vars_pattern is None:
        raise ValueError("reshape.operation=melt requires reshape.value_vars or reshape.value_vars_pattern")

    pattern = re.compile(reshape.value_vars_pattern)
    id_vars = set(reshape.id_vars)
    matched = [
        column
        for column in dataframe.columns
        if column not in id_vars and pattern.fullmatch(str(column))
    ]
    if not matched:
        raise ValueError(
            "reshape.value_vars_pattern did not match any columns after excluding reshape.id_vars"
        )
    return matched


def _parse_datetime_column(series: pd.Series) -> pd.Series:
    normalized = series.map(lambda value: value.strip() if isinstance(value, str) else value)
    non_null = normalized[normalized.notna()]
    if non_null.empty:
        return pd.to_datetime(normalized, errors="coerce")

    as_text = non_null.map(str)
    if as_text.str.fullmatch(r"\d{4}_\d{2}_\d{2}").all():
        return pd.to_datetime(normalized, format="%Y_%m_%d", errors="coerce")
    if as_text.str.fullmatch(r"\d{4}-\d{2}-\d{2}").all():
        return pd.to_datetime(normalized, format="%Y-%m-%d", errors="coerce")
    if as_text.str.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z").all():
        return pd.to_datetime(normalized, format="%Y-%m-%dT%H:%M:%SZ", errors="coerce")

    # Mixed is explicit and avoids pandas' format inference warning.
    return pd.to_datetime(normalized, format="mixed", errors="coerce")
