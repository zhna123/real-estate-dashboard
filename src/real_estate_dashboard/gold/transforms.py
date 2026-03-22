from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import polars as pl

from .config_loader import GoldDatasetConfig, GoldLocationScopeConfig, load_gold_location_scope

REDFIN_METRIC_COLUMNS = (
    "median_sale_price",
    "median_sale_price_yoy",
    "median_dom",
    "inventory",
    "months_of_supply",
    "avg_sale_to_list",
)


@lru_cache(maxsize=1)
def _load_scope_config() -> GoldLocationScopeConfig:
    config_path = Path(__file__).resolve().parents[3] / "config" / "gold_location_scope.yaml"
    return load_gold_location_scope(config_path)


def _to_month_end(column: str) -> pl.Expr:
    return pl.col(column).cast(pl.Datetime, strict=False).dt.month_end().cast(pl.Datetime, strict=False).alias("month_end")


def _normalize_geo_name(value: str) -> str:
    return " ".join(value.strip().split()).lower()


def _normalize_name_expr(column_name: str) -> pl.Expr:
    return (
        pl.col(column_name)
        .cast(pl.String, strict=False)
        .str.replace_all(r"\s+", " ")
        .str.strip_chars()
        .str.to_lowercase()
    )


def _build_location_key(location_level: str, state: str, location_name: str) -> str:
    return f"{_normalize_geo_name(location_level)}|{_normalize_geo_name(state)}|{_normalize_geo_name(location_name)}"


def _normalize_county_label(value: str) -> str:
    cleaned = " ".join((value or "").strip().split())
    if "," in cleaned:
        cleaned = cleaned.split(",", maxsplit=1)[0].strip()
    if cleaned.lower().endswith(" county"):
        cleaned = cleaned[: -len(" county")].strip()
    return cleaned


def _normalize_county_expr(column_name: str) -> pl.Expr:
    return (
        pl.col(column_name)
        .cast(pl.String, strict=False)
        .str.replace_all(r"\s+", " ")
        .str.strip_chars()
        .str.replace_all(r",\s*[A-Za-z]{2}$", "")
        .str.replace_all(r"\s+County$", "")
        .str.to_lowercase()
    )


def _build_date_key(month_end: pl.Expr) -> pl.Expr:
    return (
        (month_end.dt.year() * pl.lit(100, dtype=pl.Int32) + month_end.dt.month())
        .cast(pl.Int32, strict=False)
        .alias("date_key")
    )


def _extract_county_name_from_redfin(region: str) -> str:
    cleaned = region.strip()
    if "," in cleaned:
        cleaned = cleaned.split(",", maxsplit=1)[0]
    return cleaned


def _select_month_end_from_input(df: pl.DataFrame) -> pl.DataFrame:
    if "period_end" in df.columns:
        return df.select(_to_month_end("period_end"))
    if "date" in df.columns:
        return df.select(_to_month_end("date"))
    raise ValueError("Could not resolve monthly date column from input for dim_date.")


def _build_dim_date(inputs: dict[str, pl.DataFrame]) -> pl.DataFrame:
    month_frames = [_select_month_end_from_input(frame) for frame in inputs.values()]
    if not month_frames:
        raise ValueError("dim_date requires at least one source input.")

    month_end_df = pl.concat(month_frames, how="vertical").drop_nulls(["month_end"]).unique(["month_end"]).sort("month_end")
    return (
        month_end_df.with_columns(
            _build_date_key(pl.col("month_end")),
            pl.col("month_end").dt.year().cast(pl.Int16, strict=False).alias("year"),
            pl.col("month_end").dt.month().cast(pl.Int8, strict=False).alias("month"),
            pl.col("month_end").dt.month_start().cast(pl.Datetime, strict=False).alias("month_start"),
            pl.col("month_end").dt.quarter().cast(pl.Int8, strict=False).alias("quarter"),
            (pl.col("month_end").dt.month() == 12).alias("is_year_end"),
        )
        .select(
            "date_key",
            "month_end",
            "year",
            "month",
            "month_start",
            "quarter",
            "is_year_end",
        )
        .sort("month_end")
    )


def _build_dim_location(inputs: dict[str, pl.DataFrame]) -> pl.DataFrame:
    scope = _load_scope_config()
    state = scope.metro_focus.state
    metro_name = scope.metro_focus.name
    metro_key = _build_location_key("metro", state, metro_name)
    all_residential = "All Residential"

    county_alias_to_canonical: dict[str, str] = {}
    for county in scope.counties_focus:
        for alias in county.aliases:
            county_alias_to_canonical[_normalize_geo_name(alias)] = county.canonical_county_name

    rows: list[dict[str, object]] = [
        {
            "location_key": metro_key,
            "location_level": "metro",
            "hierarchy_level": "metro",
            "location_name": metro_name,
            "state": state,
            "market_code": scope.metro_focus.market_code,
            "parent_metro_key": None,
            "parent_county_key": None,
            "city_name": None,
            "county_name": None,
            "city_county_key": None,
            "display_name": metro_name,
            "custom_region_id": None,
            "custom_region_name": None,
            "is_focus_location": True,
        }
    ]

    county_key_by_name: dict[str, str] = {}
    redfin_county = inputs.get("redfin.county_market_tracker")
    if redfin_county is not None:
        county_rows = redfin_county.filter(
            (
                pl.col("parent_metro_region")
                .cast(pl.String, strict=False)
                .str.to_lowercase()
                .str.contains("atlanta")
            )
            & (pl.col("state_code").cast(pl.String, strict=False) == pl.lit(state))
            & (pl.col("property_type").cast(pl.String, strict=False) == pl.lit(all_residential))
        ).select(pl.col("region").cast(pl.String, strict=False).alias("region"))
        for row in county_rows.unique().iter_rows(named=True):
            region_raw = row["region"] or ""
            canonical_county = county_alias_to_canonical.get(_normalize_geo_name(region_raw))
            if canonical_county is None:
                canonical_county = county_alias_to_canonical.get(_normalize_geo_name(_extract_county_name_from_redfin(region_raw)))
            if canonical_county is None:
                continue
            county_key = _build_location_key("county", state, canonical_county)
            county_key_by_name[_normalize_geo_name(canonical_county)] = county_key
            rows.append(
                {
                    "location_key": county_key,
                    "location_level": "county",
                    "hierarchy_level": "region",
                    "location_name": canonical_county,
                    "state": state,
                    "market_code": None,
                    "parent_metro_key": metro_key,
                    "parent_county_key": None,
                    "city_name": None,
                    "county_name": _normalize_county_label(canonical_county),
                    "city_county_key": None,
                    "display_name": canonical_county,
                    "custom_region_id": None,
                    "custom_region_name": None,
                    "is_focus_location": True,
                }
            )

    city_expected_county = _analysis_scope_city_expected_county_map(scope)
    city_focus_names = {_normalize_geo_name(city.canonical_city_name): city.canonical_city_name for city in scope.cities_focus}

    city_custom_region_lookup: dict[str, tuple[str, str]] = {}
    for region in scope.custom_regions:
        for city_name in region.member_cities:
            city_custom_region_lookup[_normalize_geo_name(city_name)] = (
                region.custom_region_id,
                region.custom_region_name,
            )
            city_focus_names.setdefault(_normalize_geo_name(city_name), city_name)

    zillow_city = inputs.get("zillow.city_zhvi")
    if zillow_city is not None:
        city_rows = zillow_city.filter(
            (pl.col("statename").cast(pl.String, strict=False) == pl.lit(state))
            & (pl.col("regiontype").cast(pl.String, strict=False) == pl.lit("city"))
            & (
                pl.col("metro")
                .cast(pl.String, strict=False)
                .str.to_lowercase()
                .str.contains("atlanta")
            )
        ).select(
            pl.col("regionname").cast(pl.String, strict=False).alias("city_name"),
            pl.col("countyname").cast(pl.String, strict=False).alias("county_name"),
        )

        for row in city_rows.unique().iter_rows(named=True):
            city_name = row["city_name"] or ""
            normalized_city_name = _normalize_geo_name(city_name)
            canonical_city_name = city_focus_names.get(normalized_city_name)
            if canonical_city_name is None:
                continue

            expected_county = city_expected_county.get(normalized_city_name)
            source_county = row["county_name"] or ""
            county_candidate = expected_county if expected_county else source_county
            county_display = _normalize_county_label(county_candidate)
            city_county_key = f"{canonical_city_name}|{county_display}" if county_display else canonical_city_name
            parent_county_key = county_key_by_name.get(_normalize_geo_name(county_candidate))
            custom_region = city_custom_region_lookup.get(normalized_city_name)

            rows.append(
                {
                    "location_key": _build_location_key("city_county", state, city_county_key),
                    "location_level": "city_county",
                    "hierarchy_level": "city_county",
                    "location_name": canonical_city_name,
                    "state": state,
                    "market_code": None,
                    "parent_metro_key": metro_key,
                    "parent_county_key": parent_county_key,
                    "city_name": canonical_city_name,
                    "county_name": county_display if county_display else None,
                    "city_county_key": city_county_key,
                    "display_name": (
                        f"{canonical_city_name} ({county_display})" if county_display else canonical_city_name
                    ),
                    "custom_region_id": custom_region[0] if custom_region else None,
                    "custom_region_name": custom_region[1] if custom_region else None,
                    "is_focus_location": True,
                }
            )

    for region in scope.custom_regions:
        rows.append(
            {
                "location_key": _build_location_key("custom_region", state, region.custom_region_name),
                "location_level": "custom_region",
                "hierarchy_level": "region",
                "location_name": region.custom_region_name,
                "state": state,
                "market_code": None,
                "parent_metro_key": metro_key,
                "parent_county_key": None,
                "city_name": None,
                "county_name": None,
                "city_county_key": None,
                "display_name": region.custom_region_name,
                "custom_region_id": region.custom_region_id,
                "custom_region_name": region.custom_region_name,
                "is_focus_location": True,
            }
        )

    return (
        pl.DataFrame(rows)
        .unique(subset=["location_key"], keep="first")
        .select(
            pl.col("location_key").cast(pl.Utf8),
            pl.col("location_level").cast(pl.Utf8),
            pl.col("hierarchy_level").cast(pl.Utf8),
            pl.col("location_name").cast(pl.Utf8),
            pl.col("state").cast(pl.Utf8),
            pl.col("market_code").cast(pl.Utf8),
            pl.col("parent_metro_key").cast(pl.Utf8),
            pl.col("parent_county_key").cast(pl.Utf8),
            pl.col("city_name").cast(pl.Utf8),
            pl.col("county_name").cast(pl.Utf8),
            pl.col("city_county_key").cast(pl.Utf8),
            pl.col("display_name").cast(pl.Utf8),
            pl.col("custom_region_id").cast(pl.Utf8),
            pl.col("custom_region_name").cast(pl.Utf8),
            pl.col("is_focus_location").cast(pl.Boolean),
        )
        .sort(["location_level", "location_name"])
    )


def _require_input(inputs: dict[str, pl.DataFrame], key: str) -> pl.DataFrame:
    if key not in inputs:
        raise ValueError(f"Missing required input dataframe: {key}")
    return inputs[key]


def _get_dim_location(inputs: dict[str, pl.DataFrame]) -> pl.DataFrame:
    return _require_input(inputs, "gold.dim_location")


def _join_location_key(
    *,
    base: pl.DataFrame,
    dim_location: pl.DataFrame,
    location_level: str,
    location_name_column: str,
    strict: bool = True,
) -> pl.DataFrame:
    dim_keys = (
        dim_location.filter(pl.col("location_level") == pl.lit(location_level))
        .with_columns(_normalize_name_expr("location_name").alias("_location_name_norm"))
        .select("location_key", "_location_name_norm")
    )

    joined = (
        base.with_columns(_normalize_name_expr(location_name_column).alias("_location_name_norm"))
        .join(dim_keys, on="_location_name_norm", how="left")
        .drop("_location_name_norm")
    )
    if strict and joined.filter(pl.col("location_key").is_null()).height > 0:
        missing = joined.filter(pl.col("location_key").is_null()).select(location_name_column).unique().head(5)
        raise ValueError(
            f"Failed to map {location_level} rows to dim_location keys. Sample missing names: {missing.to_dicts()}"
        )
    if not strict:
        joined = joined.filter(pl.col("location_key").is_not_null())
    return joined


def _join_city_county_location_key(
    *,
    base: pl.DataFrame,
    dim_location: pl.DataFrame,
    location_name_column: str,
    county_name_column: str,
    strict: bool = True,
) -> pl.DataFrame:
    dim_keys = (
        dim_location.filter(pl.col("location_level") == pl.lit("city_county"))
        .with_columns(
            _normalize_name_expr("city_name").alias("_location_name_norm"),
            _normalize_county_expr("county_name").alias("_county_name_norm"),
        )
        .select("location_key", "_location_name_norm", "_county_name_norm")
    )

    joined = (
        base.with_columns(
            _normalize_name_expr(location_name_column).alias("_location_name_norm"),
            _normalize_county_expr(county_name_column).alias("_county_name_norm"),
        )
        .join(dim_keys, on=["_location_name_norm", "_county_name_norm"], how="left")
        .drop("_location_name_norm", "_county_name_norm")
    )
    if strict and joined.filter(pl.col("location_key").is_null()).height > 0:
        missing = (
            joined.filter(pl.col("location_key").is_null())
            .select(location_name_column, county_name_column)
            .unique()
            .head(5)
        )
        raise ValueError(
            "Failed to map city_county rows to dim_location keys. "
            f"Sample missing pairs: {missing.to_dicts()}"
        )
    if not strict:
        joined = joined.filter(pl.col("location_key").is_not_null())
    return joined


def _aggregate_location_monthly(
    base: pl.DataFrame,
    metric_columns: tuple[str, ...],
    *,
    group_keys: tuple[str, ...] = ("location_key", "month_end"),
) -> pl.DataFrame:
    return (
        base.group_by(list(group_keys))
        .agg([pl.col(metric).cast(pl.Float64, strict=False).mean().alias(metric) for metric in metric_columns])
        .sort(list(group_keys))
    )


def _aggregate_mortgage_monthly(df: pl.DataFrame) -> pl.DataFrame:
    return (
        df.select(_to_month_end("date"), pl.col("value").cast(pl.Float64, strict=False).alias("value"))
        .group_by("month_end")
        .agg(pl.col("value").mean().alias("mortgage_rate_monthly_avg"))
        .sort("month_end")
        .with_columns(
            pl.lit("fred").alias("_meta_source_system"),
            pl.lit("mortgage_rates").alias("_meta_source_dataset"),
        )
    )


def _redfin_city_focus_names(scope: GoldLocationScopeConfig) -> set[str]:
    return {_normalize_geo_name(city.canonical_city_name) for city in scope.cities_focus}


def _redfin_custom_region_member_names(scope: GoldLocationScopeConfig) -> set[str]:
    names: set[str] = set()
    for region in scope.custom_regions:
        for city_name in region.member_cities:
            names.add(_normalize_geo_name(city_name))
    return names


def _analysis_scope_city_expected_county_map(scope: GoldLocationScopeConfig) -> dict[str, str]:
    # Explicit analysis-scope rule:
    # configured city -> expected county mapping for analysis scope.
    county_alias_to_physical: dict[str, str] = {}
    for county in scope.counties_focus:
        canonical_short = _normalize_county_label(county.canonical_county_name)
        for alias in county.aliases:
            county_alias_to_physical[_normalize_geo_name(alias)] = canonical_short

    resolved: dict[str, str] = {}
    for city in scope.cities_focus:
        normalized_city = _normalize_geo_name(city.canonical_city_name)
        expected_county_raw = city.expected_county
        expected_county_normalized = _normalize_geo_name(expected_county_raw)
        expected_county_short = _normalize_county_label(expected_county_raw)

        # Keep city_county at physical county level. North Fulton is a derived region, not a county.
        if expected_county_normalized in {_normalize_geo_name("North Fulton"), _normalize_geo_name("north fulton")}:
            expected_county_short = _normalize_county_label("Fulton County")
        else:
            expected_county_short = county_alias_to_physical.get(expected_county_normalized, expected_county_short)

        resolved[normalized_city] = expected_county_short
    return resolved


def _focus_county_names(scope: GoldLocationScopeConfig) -> set[str]:
    return {
        _normalize_geo_name(county.canonical_county_name)
        for county in scope.counties_focus
        if _normalize_geo_name(county.canonical_county_name) != _normalize_geo_name("North Fulton")
    }


def _base_redfin_rows(df: pl.DataFrame, *, scope: GoldLocationScopeConfig) -> pl.DataFrame:
    return df.filter(
        (pl.col("state_code").cast(pl.String, strict=False) == pl.lit(scope.metro_focus.state))
        & (pl.col("property_type").cast(pl.String, strict=False) == pl.lit("All Residential"))
    ).with_columns(
        pl.when(
            pl.col("is_seasonally_adjusted")
            .cast(pl.String, strict=False)
            .str.to_lowercase()
            == pl.lit("true")
        )
        .then(pl.lit("SA"))
        .when(
            pl.col("is_seasonally_adjusted")
            .cast(pl.String, strict=False)
            .str.to_lowercase()
            == pl.lit("false")
        )
        .then(pl.lit("NSA"))
        .otherwise(pl.lit(None, dtype=pl.Utf8))
        .alias("seasonal_adj_flag")
    ).filter(pl.col("seasonal_adj_flag").is_not_null())


def _base_redfin_city_geo_rows(
    *,
    base: pl.DataFrame,
    scope: GoldLocationScopeConfig,
    include_city_names: set[str],
) -> pl.DataFrame:
    city_expected_county = _analysis_scope_city_expected_county_map(scope)
    return (
        base.filter(
            pl.col("parent_metro_region")
            .cast(pl.String, strict=False)
            .str.to_lowercase()
            .str.contains("atlanta")
        )
        .with_columns(pl.col("region").cast(pl.String, strict=False).alias("location_name"))
        .filter(_normalize_name_expr("location_name").is_in(list(include_city_names)))
        .with_columns(
            # Redfin city rows do not carry county directly in this pipeline;
            # assign county via configured city -> expected county mapping.
            pl.col("location_name")
            .map_elements(
                lambda city_name: city_expected_county.get(_normalize_geo_name(city_name or "")),
                return_dtype=pl.Utf8,
            )
            .alias("county_name")
        )
        .filter(pl.col("county_name").is_not_null())
        .select(
            _to_month_end("period_end"),
            "location_name",
            "county_name",
            "seasonal_adj_flag",
            *[pl.col(metric) for metric in REDFIN_METRIC_COLUMNS],
        )
    )


def _resolve_fact_level(dataset_name: str) -> str:
    if "_metro_" in dataset_name:
        return "metro"
    if "_county_" in dataset_name:
        return "county"
    if "_city_" in dataset_name:
        return "city"
    if "_custom_region_" in dataset_name:
        return "custom_region"
    raise ValueError(f"Unsupported fact dataset level in dataset name: {dataset_name}")


def _zori_source_dataset_name(level: str, seasonal_adj_flag: str) -> str:
    base_by_level = {
        "metro": "metro_zori",
        "county": "county_zori",
        "city": "city_zori",
        "custom_region": "city_zori",
    }
    if level not in base_by_level:
        raise ValueError(f"Unsupported zori level: {level}")
    base = base_by_level[level]
    return base if seasonal_adj_flag == "SA" else f"{base}_nsa"


def _build_redfin_fact(
    *,
    source_df: pl.DataFrame,
    dim_location: pl.DataFrame,
    scope: GoldLocationScopeConfig,
    level: str,
) -> pl.DataFrame:
    base = _base_redfin_rows(source_df, scope=scope)

    if level == "metro":
        base = base.filter(pl.col("region").cast(pl.String, strict=False) == pl.lit(scope.metro_focus.redfin_region)).select(
            _to_month_end("period_end"),
            pl.lit(scope.metro_focus.name).alias("location_name"),
            "seasonal_adj_flag",
            *[pl.col(metric) for metric in REDFIN_METRIC_COLUMNS],
        )
    elif level == "county":
        county_name_set = _focus_county_names(scope)
        base = (
            base.filter(
                pl.col("parent_metro_region")
                .cast(pl.String, strict=False)
                .str.to_lowercase()
                .str.contains("atlanta")
            )
            .with_columns(
                pl.col("region")
                .cast(pl.String, strict=False)
                .str.replace_all(r",\s*[A-Za-z]{2}$", "")
                .alias("location_name")
            )
            .filter(_normalize_name_expr("location_name").is_in(list(county_name_set)))
            .select(
                _to_month_end("period_end"),
                "location_name",
                "seasonal_adj_flag",
                *[pl.col(metric) for metric in REDFIN_METRIC_COLUMNS],
            )
        )
    elif level == "city":
        city_name_set = _redfin_city_focus_names(scope)
        base = _base_redfin_city_geo_rows(base=base, scope=scope, include_city_names=city_name_set)
    elif level == "custom_region":
        custom_member_set = _redfin_custom_region_member_names(scope)
        city_base = _base_redfin_city_geo_rows(base=base, scope=scope, include_city_names=custom_member_set)
        city_with_keys = _join_city_county_location_key(
            base=city_base,
            dim_location=dim_location,
            location_name_column="location_name",
            county_name_column="county_name",
            strict=False,
        )
        city_fact = _aggregate_location_monthly(
            city_with_keys,
            REDFIN_METRIC_COLUMNS,
            group_keys=("location_key", "month_end", "seasonal_adj_flag"),
        )
        custom_fact = _aggregate_custom_region_from_city_fact(
            city_fact=city_fact,
            dim_location=dim_location,
            metric_columns=REDFIN_METRIC_COLUMNS,
            source_system="redfin",
            source_dataset="city_market_tracker",
        )
        return custom_fact
    else:
        raise ValueError(f"Unsupported redfin fact level: {level}")

    if level == "city":
        with_keys = _join_city_county_location_key(
            base=base,
            dim_location=dim_location,
            location_name_column="location_name",
            county_name_column="county_name",
        )
    else:
        with_keys = _join_location_key(
            base=base,
            dim_location=dim_location,
            location_level=level,
            location_name_column="location_name",
        )
    fact = _aggregate_location_monthly(
        with_keys,
        REDFIN_METRIC_COLUMNS,
        group_keys=("location_key", "month_end", "seasonal_adj_flag"),
    )
    return fact.with_columns(
        pl.lit("redfin").alias("_meta_source_system"),
        pl.lit(f"{level}_market_tracker").alias("_meta_source_dataset"),
    )


def _base_zillow_geo_rows(
    df: pl.DataFrame,
    *,
    scope: GoldLocationScopeConfig,
    level: str,
    value_column: str,
    include_city_names: set[str] | None = None,
) -> pl.DataFrame:
    base = df.filter(pl.col("statename").cast(pl.String, strict=False) == pl.lit(scope.metro_focus.state))

    if level == "metro":
        return base.filter(
            (pl.col("regiontype").cast(pl.String, strict=False) == pl.lit(scope.metro_focus.zillow_regiontype))
            & (pl.col("regionname").cast(pl.String, strict=False) == pl.lit(scope.metro_focus.zillow_regionname))
        ).select(
            _to_month_end("period_end"),
            pl.lit(scope.metro_focus.name).alias("location_name"),
            pl.col(value_column),
        ).drop_nulls([value_column])

    if level == "county":
        county_name_set = _focus_county_names(scope)
        return base.filter(
            (pl.col("regiontype").cast(pl.String, strict=False) == pl.lit("county"))
            & (
                pl.col("metro")
                .cast(pl.String, strict=False)
                .str.to_lowercase()
                .str.contains("atlanta")
            )
        ).with_columns(
            pl.col("regionname").cast(pl.String, strict=False).str.replace_all(r",\s*[A-Za-z]{2}$", "").alias("location_name")
        ).filter(_normalize_name_expr("location_name").is_in(list(county_name_set))).select(
            _to_month_end("period_end"),
            "location_name",
            pl.col(value_column),
        ).drop_nulls([value_column])

    if level == "city":
        city_base = base.filter(
            (pl.col("regiontype").cast(pl.String, strict=False) == pl.lit("city"))
            & (
                pl.col("metro")
                .cast(pl.String, strict=False)
                .str.to_lowercase()
                .str.contains("atlanta")
            )
        ).with_columns(
            pl.col("regionname").cast(pl.String, strict=False).alias("location_name"),
            pl.col("countyname").cast(pl.String, strict=False).alias("county_name"),
        )
        if include_city_names is not None:
            city_base = city_base.filter(_normalize_name_expr("location_name").is_in(list(include_city_names)))
        return city_base.select(_to_month_end("period_end"), "location_name", "county_name", pl.col(value_column)).drop_nulls(
            [value_column]
        )

    raise ValueError(f"Unsupported zillow level: {level}")


def _build_zillow_fact(
    *,
    source_df: pl.DataFrame,
    dim_location: pl.DataFrame,
    scope: GoldLocationScopeConfig,
    level: str,
    value_column: str,
    source_dataset: str,
) -> pl.DataFrame:
    if level == "custom_region":
        custom_member_set = _redfin_custom_region_member_names(scope)
        city_rows = _base_zillow_geo_rows(
            source_df,
            scope=scope,
            level="city",
            value_column=value_column,
            include_city_names=custom_member_set,
        )
        city_with_keys = _join_city_county_location_key(
            base=city_rows,
            dim_location=dim_location,
            location_name_column="location_name",
            county_name_column="county_name",
            strict=False,
        )
        city_fact = _aggregate_location_monthly(city_with_keys, (value_column,))
        return _aggregate_custom_region_from_city_fact(
            city_fact=city_fact,
            dim_location=dim_location,
            metric_columns=(value_column,),
            source_system="zillow",
            source_dataset=source_dataset,
        )

    include_city_names = _redfin_city_focus_names(scope) if level == "city" else None
    base = _base_zillow_geo_rows(
        source_df,
        scope=scope,
        level=level,
        value_column=value_column,
        include_city_names=include_city_names,
    )
    if level == "city":
        with_keys = _join_city_county_location_key(
            base=base,
            dim_location=dim_location,
            location_name_column="location_name",
            county_name_column="county_name",
        )
    else:
        with_keys = _join_location_key(
            base=base,
            dim_location=dim_location,
            location_level=level,
            location_name_column="location_name",
        )
    fact = _aggregate_location_monthly(with_keys, (value_column,))
    return fact.with_columns(
        pl.lit("zillow").alias("_meta_source_system"),
        pl.lit(source_dataset).alias("_meta_source_dataset"),
    )


def _aggregate_custom_region_from_city_fact(
    *,
    city_fact: pl.DataFrame,
    dim_location: pl.DataFrame,
    metric_columns: tuple[str, ...],
    source_system: str,
    source_dataset: str,
) -> pl.DataFrame:
    city_region_map = dim_location.filter(
        (pl.col("location_level") == pl.lit("city_county")) & pl.col("custom_region_id").is_not_null()
    ).select(
        pl.col("location_key").alias("city_location_key"),
        pl.col("custom_region_id"),
    )

    # Roll up only city rows that are explicitly mapped into configured custom regions.
    rolled = city_fact.join(city_region_map, left_on="location_key", right_on="city_location_key", how="inner")
    group_keys = ["custom_region_id", "month_end"]
    select_columns = ["location_key", "month_end"]
    if "seasonal_adj_flag" in city_fact.columns:
        group_keys.append("seasonal_adj_flag")
        select_columns.append("seasonal_adj_flag")

    grouped = rolled.group_by(group_keys).agg(
        pl.col("location_key").n_unique().cast(pl.Int64).alias("member_city_count"),
        *[pl.col(metric).mean().alias(metric) for metric in metric_columns],
    )

    custom_region_keys = dim_location.filter(pl.col("location_level") == pl.lit("custom_region")).select(
        "location_key",
        "custom_region_id",
    )
    return grouped.join(custom_region_keys, on="custom_region_id", how="inner").select(
        *select_columns,
        "member_city_count",
        *metric_columns,
    ).sort(select_columns).with_columns(
        pl.lit(source_system).alias("_meta_source_system"),
        pl.lit(source_dataset).alias("_meta_source_dataset"),
    )


def _build_zillow_zori_fact_unified(
    *,
    sa_df: pl.DataFrame,
    nsa_df: pl.DataFrame,
    dim_location: pl.DataFrame,
    scope: GoldLocationScopeConfig,
    level: str,
) -> pl.DataFrame:
    sa_source_dataset = _zori_source_dataset_name(level, "SA")
    nsa_source_dataset = _zori_source_dataset_name(level, "NSA")
    sa_fact = _build_zillow_fact(
        source_df=sa_df,
        dim_location=dim_location,
        scope=scope,
        level=level,
        value_column="zori",
        source_dataset=sa_source_dataset,
    ).with_columns(pl.lit("SA").alias("seasonal_adj_flag"))
    nsa_fact = _build_zillow_fact(
        source_df=nsa_df,
        dim_location=dim_location,
        scope=scope,
        level=level,
        value_column="zori",
        source_dataset=nsa_source_dataset,
    ).with_columns(pl.lit("NSA").alias("seasonal_adj_flag"))
    return pl.concat([sa_fact, nsa_fact], how="vertical").sort(["location_key", "month_end", "seasonal_adj_flag"])


def _build_fact_dataset(inputs: dict[str, pl.DataFrame], dataset_name: str) -> pl.DataFrame:
    scope = _load_scope_config()

    if dataset_name == "fact_fred_mortgage_rates_monthly":
        return _aggregate_mortgage_monthly(_require_input(inputs, "fred.mortgage_rates"))

    dim_location = _get_dim_location(inputs)

    if dataset_name.startswith("fact_redfin_"):
        level = _resolve_fact_level(dataset_name)
        source_key = {
            "metro": "redfin.metro_market_tracker",
            "county": "redfin.county_market_tracker",
            "city": "redfin.city_market_tracker",
            "custom_region": "redfin.city_market_tracker",
        }[level]
        return _build_redfin_fact(
            source_df=_require_input(inputs, source_key),
            dim_location=dim_location,
            scope=scope,
            level=level,
        )

    if dataset_name.startswith("fact_zillow_zhvi_"):
        level = _resolve_fact_level(dataset_name)
        source_key = {
            "metro": "zillow.metro_zhvi",
            "county": "zillow.county_zhvi",
            "city": "zillow.city_zhvi",
            "custom_region": "zillow.city_zhvi",
        }[level]
        return _build_zillow_fact(
            source_df=_require_input(inputs, source_key),
            dim_location=dim_location,
            scope=scope,
            level=level,
            value_column="zhvi",
            source_dataset=source_key.split(".", maxsplit=1)[1],
        )

    if dataset_name.startswith("fact_zillow_zori_"):
        level = _resolve_fact_level(dataset_name)
        source_key_sa = f"zillow.{_zori_source_dataset_name(level, 'SA')}"
        source_key_nsa = f"zillow.{_zori_source_dataset_name(level, 'NSA')}"
        return _build_zillow_zori_fact_unified(
            sa_df=_require_input(inputs, source_key_sa),
            nsa_df=_require_input(inputs, source_key_nsa),
            dim_location=dim_location,
            scope=scope,
            level=level,
        )

    raise ValueError(f"Unsupported fact dataset: {dataset_name}")


def run_gold_transforms(inputs: dict[str, pl.DataFrame], dataset_config: GoldDatasetConfig) -> pl.DataFrame:
    dataset_name = dataset_config.gold_dataset

    if dataset_name == "dim_location":
        return _build_dim_location(inputs)
    if dataset_name == "dim_date":
        return _build_dim_date(inputs)

    if dataset_name.startswith("fact_"):
        return _build_fact_dataset(inputs, dataset_name)

    raise ValueError(f"Unsupported gold dataset transform: {dataset_name}")
