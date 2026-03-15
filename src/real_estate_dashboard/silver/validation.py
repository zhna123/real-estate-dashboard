from __future__ import annotations

import pandas as pd


def build_validation_report(
    *,
    input_dataframe: pd.DataFrame,
    output_dataframe: pd.DataFrame,
    unique_key_columns: tuple[str, ...],
) -> dict:
    input_row_count = len(input_dataframe)
    output_row_count = len(output_dataframe)
    row_count_matches = input_row_count == output_row_count

    null_counts = {
        column: int(count)
        for column, count in output_dataframe.isnull().sum().to_dict().items()
        if int(count) > 0
    }

    duplicate_count = 0
    if unique_key_columns:
        missing = [column for column in unique_key_columns if column not in output_dataframe.columns]
        if missing:
            raise ValueError(f"unique_key_columns includes missing columns: {missing}")
        duplicate_count = int(output_dataframe.duplicated(subset=list(unique_key_columns)).sum())

    return {
        "input_row_count": input_row_count,
        "output_row_count": output_row_count,
        "row_count_matches": row_count_matches,
        "null_counts_non_zero": null_counts,
        "duplicate_count_on_keys": duplicate_count,
    }
