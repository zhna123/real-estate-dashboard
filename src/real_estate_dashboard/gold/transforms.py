from __future__ import annotations

import polars as pl

from .config_loader import GoldDatasetConfig, GoldSourceRef


def _filter_redfin_atlanta(df: pl.DataFrame, filters: dict[str, str]) -> pl.DataFrame:
    filtered = df
    for column_name, expected_value in filters.items():
        filtered = filtered.filter(pl.col(column_name).cast(pl.String, strict=False) == pl.lit(expected_value))
    return filtered


def _filter_zillow_atlanta(df: pl.DataFrame, filters: dict[str, str]) -> pl.DataFrame:
    filtered = df
    for column_name, expected_value in filters.items():
        filtered = filtered.filter(pl.col(column_name).cast(pl.String, strict=False) == pl.lit(expected_value))
    return filtered


def _to_month_end(column: str) -> pl.Expr:
    return pl.col(column).dt.month_end().alias("month_end")


def _aggregate_mortgage_monthly(df: pl.DataFrame) -> pl.DataFrame:
    return (
        df.select(_to_month_end("date"), pl.col("value").cast(pl.Float64, strict=False).alias("value"))
        .group_by("month_end")
        .agg(pl.col("value").mean().alias("mortgage_rate_monthly_avg"))
        .sort("month_end")
    )

def _prepare_redfin_monthly(df: pl.DataFrame) -> pl.DataFrame:
    return (
        df.select(
            _to_month_end("period_end"),
            pl.col("median_sale_price").cast(pl.Float64, strict=False).alias("median_sale_price"),
            pl.col("median_sale_price_yoy").cast(pl.Float64, strict=False).alias("median_sale_price_yoy"),
            pl.col("median_dom").cast(pl.Float64, strict=False).alias("median_dom"),
            pl.col("inventory").cast(pl.Float64, strict=False).alias("inventory"),
            pl.col("months_of_supply").cast(pl.Float64, strict=False).alias("months_of_supply"),
            pl.col("avg_sale_to_list").cast(pl.Float64, strict=False).alias("avg_sale_to_list"),
        )
        .group_by("month_end")
        .agg(
            pl.col("median_sale_price").mean().alias("median_sale_price"),
            pl.col("median_sale_price_yoy").mean().alias("median_sale_price_yoy"),
            pl.col("median_dom").mean().alias("median_dom"),
            pl.col("inventory").mean().alias("inventory"),
            pl.col("months_of_supply").mean().alias("months_of_supply"),
            pl.col("avg_sale_to_list").mean().alias("avg_sale_to_list"),
        )
        .sort("month_end")
    )


def _prepare_zillow_monthly(df: pl.DataFrame, value_column: str) -> pl.DataFrame:
    return (
        df.select(
            _to_month_end("period_end"),
            pl.col(value_column).cast(pl.Float64, strict=False).alias(value_column),
        )
        .group_by("month_end")
        .agg(pl.col(value_column).mean().alias(value_column))
        .sort("month_end")
    )


def _full_join_monthly(left: pl.DataFrame, right: pl.DataFrame) -> pl.DataFrame:
    joined = left.join(right, on="month_end", how="full")
    if "month_end_right" in joined.columns:
        joined = joined.with_columns(
            pl.coalesce([pl.col("month_end"), pl.col("month_end_right")]).alias("month_end")
        ).drop("month_end_right")
    return joined


def _assert_unique_month_end(df: pl.DataFrame, context: str) -> None:
    if "month_end" not in df.columns:
        raise ValueError(f"{context} is missing required column 'month_end'.")
    duplicated = df.group_by("month_end").len().filter(pl.col("len") > 1)
    if duplicated.height > 0:
        raise ValueError(f"Duplicate month_end rows detected in {context} after joins.")


def _source_key(source_ref: GoldSourceRef) -> str:
    return f"{source_ref.source_system}.{source_ref.source_dataset}"


def _validate_single_source_role(
    *,
    dataset_name: str,
    role_name: str,
    source_keys: list[str],
) -> str:
    if len(source_keys) != 1:
        if len(source_keys) == 0:
            raise ValueError(
                f"Dataset '{dataset_name}' is missing required source role '{role_name}'."
            )
        raise ValueError(
            f"Dataset '{dataset_name}' has ambiguous source role '{role_name}': {source_keys}."
        )
    return source_keys[0]


def _resolve_required_input_keys(dataset_config: GoldDatasetConfig) -> dict[str, str]:
    role_candidates: dict[str, list[str]] = {
        "redfin.metro_market_tracker": [],
        "zillow.metro_zhvi": [],
        "zillow.metro_zori": [],
        "fred.mortgage_rates": [],
    }

    for source_ref in dataset_config.sources:
        source_key = _source_key(source_ref)
        if source_key == "redfin.metro_market_tracker":
            role_candidates["redfin.metro_market_tracker"].append(source_key)
        elif source_key == "zillow.metro_zhvi":
            role_candidates["zillow.metro_zhvi"].append(source_key)
        elif source_key in {"zillow.metro_zori", "zillow.metro_zori_nsa"}:
            # A dataset must resolve exactly one zori series: SA or NSA.
            role_candidates["zillow.metro_zori"].append(source_key)
        elif source_key == "fred.mortgage_rates":
            role_candidates["fred.mortgage_rates"].append(source_key)

    return {
        "redfin_key": _validate_single_source_role(
            dataset_name=dataset_config.gold_dataset,
            role_name="redfin.metro_market_tracker",
            source_keys=role_candidates["redfin.metro_market_tracker"],
        ),
        "zhvi_key": _validate_single_source_role(
            dataset_name=dataset_config.gold_dataset,
            role_name="zillow.metro_zhvi",
            source_keys=role_candidates["zillow.metro_zhvi"],
        ),
        "zori_key": _validate_single_source_role(
            dataset_name=dataset_config.gold_dataset,
            role_name="zillow.metro_zori",
            source_keys=role_candidates["zillow.metro_zori"],
        ),
        "mortgage_key": _validate_single_source_role(
            dataset_name=dataset_config.gold_dataset,
            role_name="fred.mortgage_rates",
            source_keys=role_candidates["fred.mortgage_rates"],
        ),
    }


def run_gold_transforms(inputs: dict[str, pl.DataFrame], dataset_config: GoldDatasetConfig) -> pl.DataFrame:
    resolved_keys = _resolve_required_input_keys(dataset_config)
    required_input_keys = tuple(resolved_keys.values())
    for key in required_input_keys:
        if key not in inputs:
            raise ValueError(f"Missing required input dataframe: {key}")

    redfin_filters = dataset_config.atlanta_filters.get("redfin_metro_market_tracker", {})
    zillow_filters = dataset_config.atlanta_filters.get("zillow_metro", {})

    redfin_atl = _filter_redfin_atlanta(inputs[resolved_keys["redfin_key"]], redfin_filters)
    if redfin_atl.height == 0:
        raise ValueError("Redfin Atlanta filter returned zero rows for metro_market_tracker.")

    zhvi_atl = _filter_zillow_atlanta(inputs[resolved_keys["zhvi_key"]], zillow_filters)
    if zhvi_atl.height == 0:
        raise ValueError("Zillow Atlanta filter returned zero rows for metro_zhvi.")

    zori_atl = _filter_zillow_atlanta(inputs[resolved_keys["zori_key"]], zillow_filters)
    if zori_atl.height == 0:
        zori_dataset_name = resolved_keys["zori_key"].split(".", maxsplit=1)[1]
        raise ValueError(f"Zillow Atlanta filter returned zero rows for {zori_dataset_name}.")

    redfin_monthly = _prepare_redfin_monthly(redfin_atl)
    zhvi_monthly = _prepare_zillow_monthly(zhvi_atl, "zhvi")
    zori_monthly = _prepare_zillow_monthly(zori_atl, "zori")
    mortgage_monthly = _aggregate_mortgage_monthly(inputs[resolved_keys["mortgage_key"]])

    joined = _full_join_monthly(redfin_monthly, zhvi_monthly)
    joined = _full_join_monthly(joined, zori_monthly)
    joined = _full_join_monthly(joined, mortgage_monthly)
    joined = joined.unique(subset=["month_end"], keep="last").sort("month_end")
    _assert_unique_month_end(joined, dataset_config.gold_dataset)

    derived = joined.with_columns(
        pl.when((pl.col("zhvi") > 0) & pl.col("zhvi").is_not_null() & pl.col("zori").is_not_null())
        .then((pl.col("zori") * 12.0) / pl.col("zhvi"))
        .otherwise(pl.lit(None, dtype=pl.Float64))
        .alias("annualized_rent_to_price_ratio"),
        ((pl.col("inventory") / pl.col("inventory").shift(12)) - 1.0).alias("inventory_yoy"),
        (pl.col("median_dom") - pl.col("median_dom").shift(12)).alias("median_dom_yoy_days"),
        ((pl.col("zhvi") / pl.col("zhvi").shift(12)) - 1.0).alias("zhvi_yoy"),
        ((pl.col("zori") / pl.col("zori").shift(12)) - 1.0).alias("zori_yoy"),
        (pl.col("mortgage_rate_monthly_avg") - pl.col("mortgage_rate_monthly_avg").shift(1)).alias(
            "mortgage_rate_mom"
        ),
        (pl.col("months_of_supply") - pl.col("months_of_supply").shift(1)).alias("months_of_supply_mom"),
        pl.lit("Atlanta Metro").alias("market_name"),
        pl.lit("12060").alias("market_code"),
        pl.lit(dataset_config.gold_dataset).alias("gold_dataset"),
    )

    projection_columns = [
        "month_end",
        "market_name",
        "market_code",
        "gold_dataset",
        "median_sale_price",
        "median_sale_price_yoy",
        "median_dom",
        "inventory",
        "months_of_supply",
        "avg_sale_to_list",
        "zhvi",
        "zori",
        "mortgage_rate_monthly_avg",
        "annualized_rent_to_price_ratio",
        "inventory_yoy",
        "median_dom_yoy_days",
        "zhvi_yoy",
        "zori_yoy",
        "mortgage_rate_mom",
        "months_of_supply_mom",
    ]
    return derived.select(projection_columns).sort("month_end")
