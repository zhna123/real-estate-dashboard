from __future__ import annotations

import re

import polars as pl

from .config_loader import SilverDatasetConfig, SilverReshapeConfig


def run_silver_transforms(dataframe: pl.DataFrame, dataset_config: SilverDatasetConfig) -> pl.DataFrame:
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


def drop_columns(dataframe: pl.DataFrame, columns_drop: tuple[str, ...]) -> pl.DataFrame:
    if not columns_drop:
        return dataframe
    missing = [column for column in columns_drop if column not in dataframe.columns]
    if missing:
        raise ValueError(f"columns_drop includes missing columns: {missing}")
    return dataframe.drop(list(columns_drop))


def reshape_dataframe(dataframe: pl.DataFrame, dataset_config: SilverDatasetConfig) -> pl.DataFrame:
    reshape = dataset_config.reshape
    if reshape.operation == "none":
        return dataframe
    if reshape.operation == "melt":
        _require_columns(dataframe, reshape.id_vars, "reshape.id_vars")
        value_vars = _resolve_melt_value_vars(dataframe, reshape)
        return dataframe.unpivot(
            on=value_vars,
            index=list(reshape.id_vars),
            variable_name=reshape.var_name,
            value_name=reshape.value_name,
        )
    raise ValueError(f"Unsupported reshape operation: {reshape.operation}")


def cast_columns(
    dataframe: pl.DataFrame,
    *,
    date_columns: tuple[str, ...],
) -> pl.DataFrame:
    casted = dataframe
    _require_columns(casted, date_columns, "date_columns")

    for column in date_columns:
        casted = _parse_datetime_column(casted, column)

    for column in casted.columns:
        if column in date_columns:
            continue
        if casted.schema[column] != pl.String:
            continue

        normalized_expr = _normalized_numeric_text_expr(column)
        probe = casted.select(
            normalized_expr.alias("_normalized"),
            normalized_expr.cast(pl.Float64, strict=False).alias("_numeric"),
        )
        non_null_count = probe.get_column("_normalized").drop_nulls().len()
        if non_null_count == 0:
            continue
        parseable_count = probe.filter(pl.col("_normalized").is_not_null() & pl.col("_numeric").is_not_null()).height
        parse_rate = parseable_count / non_null_count

        if parse_rate >= 0.9:
            casted = casted.with_columns(normalized_expr.cast(pl.Float64, strict=False).alias(column))
    return casted


def standardize_strings(dataframe: pl.DataFrame) -> pl.DataFrame:
    standardized = dataframe
    string_columns = [column for column, dtype in standardized.schema.items() if dtype == pl.String]
    if not string_columns:
        return standardized
    expressions = [
        pl.col(column)
        .str.strip_chars()
        .str.replace_all(r"\s+", " ")
        .alias(column)
        for column in string_columns
    ]
    return standardized.with_columns(expressions)


def ensure_snapshot_lineage(dataframe: pl.DataFrame) -> pl.DataFrame:
    if "_meta_snapshot_date" not in dataframe.columns and "snapshot_date" in dataframe.columns:
        return dataframe.with_columns(
            pl.col("snapshot_date").alias("_meta_snapshot_date")
        )
    return dataframe


def _require_columns(dataframe: pl.DataFrame, columns: tuple[str, ...], field_name: str) -> None:
    if not columns:
        return
    missing = [column for column in columns if column not in dataframe.columns]
    if missing:
        raise ValueError(f"{field_name} includes missing columns: {missing}")


def _resolve_melt_value_vars(dataframe: pl.DataFrame, reshape: SilverReshapeConfig) -> list[str]:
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


def _normalized_text_expr(column: str) -> pl.Expr:
    return pl.col(column).cast(pl.Utf8, strict=False).str.strip_chars()


def _normalized_numeric_text_expr(column: str) -> pl.Expr:
    normalized = _normalized_text_expr(column)
    return (
        pl.when(normalized == "")
        .then(None)
        .otherwise(normalized)
        .str.replace_all(",", "")
    )


def _parse_datetime_column(dataframe: pl.DataFrame, column: str) -> pl.DataFrame:
    normalized = dataframe.select(_normalized_text_expr(column).alias("_value")).get_column("_value")
    sample_values = [value for value in normalized.head(1000).to_list() if isinstance(value, str) and value != ""]

    normalized_expr = _normalized_text_expr(column)
    if not sample_values:
        parser = normalized_expr.str.to_datetime(strict=False)
    elif all(re.fullmatch(r"\d{4}_\d{2}_\d{2}", value) for value in sample_values):
        parser = normalized_expr.str.strptime(pl.Datetime, "%Y_%m_%d", strict=False)
    elif all(re.fullmatch(r"\d{4}-\d{2}-\d{2}", value) for value in sample_values):
        parser = normalized_expr.str.strptime(pl.Datetime, "%Y-%m-%d", strict=False)
    elif all(re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z", value) for value in sample_values):
        parser = normalized_expr.str.strptime(pl.Datetime, "%Y-%m-%dT%H:%M:%SZ", strict=False)
    else:
        parser = normalized_expr.str.to_datetime(strict=False)
    return dataframe.with_columns(parser.alias(column))
