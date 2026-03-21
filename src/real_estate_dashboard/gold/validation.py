from __future__ import annotations

import polars as pl


def build_validation_report(
    *,
    output_dataframe: pl.DataFrame,
    unique_key_columns: tuple[str, ...],
    required_non_null_columns: tuple[str, ...],
) -> dict:
    null_counts: dict[str, int] = {}
    for column in output_dataframe.columns:
        null_count = int(output_dataframe.get_column(column).null_count())
        if null_count > 0:
            null_counts[column] = null_count

    missing_unique = [column for column in unique_key_columns if column not in output_dataframe.columns]
    if missing_unique:
        raise ValueError(f"unique_key_columns includes missing columns: {missing_unique}")

    duplicate_count = 0
    if unique_key_columns:
        duplicate_group_sizes = (
            output_dataframe.group_by(list(unique_key_columns))
            .len()
            .filter(pl.col("len") > 1)
            .get_column("len")
            .to_list()
        )
        duplicate_count = int(sum(size - 1 for size in duplicate_group_sizes))

    required_non_null_failures: dict[str, int] = {}
    for column in required_non_null_columns:
        if column not in output_dataframe.columns:
            required_non_null_failures[column] = output_dataframe.height
            continue
        null_count = int(output_dataframe.get_column(column).null_count())
        if null_count > 0:
            required_non_null_failures[column] = null_count

    min_month_end: str | None = None
    max_month_end: str | None = None
    if "month_end" in output_dataframe.columns and output_dataframe.height > 0:
        month_end_series = output_dataframe.get_column("month_end")
        min_month_end_value = month_end_series.min()
        max_month_end_value = month_end_series.max()
        min_month_end = min_month_end_value.strftime("%Y-%m-%d") if min_month_end_value is not None else None
        max_month_end = max_month_end_value.strftime("%Y-%m-%d") if max_month_end_value is not None else None

    return {
        "output_row_count": output_dataframe.height,
        "null_counts_non_zero": null_counts,
        "duplicate_count_on_keys": duplicate_count,
        "required_non_null_failures": required_non_null_failures,
        "month_coverage": {
            "min_month_end": min_month_end,
            "max_month_end": max_month_end,
        },
    }
