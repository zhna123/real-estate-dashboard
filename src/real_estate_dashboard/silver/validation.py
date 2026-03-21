from __future__ import annotations

import polars as pl


def build_validation_report(
    *,
    input_dataframe: pl.DataFrame,
    output_dataframe: pl.DataFrame,
    unique_key_columns: tuple[str, ...],
) -> dict:
    input_row_count = input_dataframe.height
    output_row_count = output_dataframe.height
    row_count_matches = input_row_count == output_row_count

    null_counts: dict[str, int] = {}
    for column in output_dataframe.columns:
        null_count = int(output_dataframe.get_column(column).null_count())
        if null_count > 0:
            null_counts[column] = null_count

    duplicate_count = 0
    if unique_key_columns:
        missing = [column for column in unique_key_columns if column not in output_dataframe.columns]
        if missing:
            raise ValueError(f"unique_key_columns includes missing columns: {missing}")
        duplicate_group_sizes = (
            output_dataframe.group_by(list(unique_key_columns))
            .len()
            .filter(pl.col("len") > 1)
            .get_column("len")
            .to_list()
        )
        duplicate_count = int(sum(size - 1 for size in duplicate_group_sizes))

    return {
        "input_row_count": input_row_count,
        "output_row_count": output_row_count,
        "row_count_matches": row_count_matches,
        "null_counts_non_zero": null_counts,
        "duplicate_count_on_keys": duplicate_count,
    }
