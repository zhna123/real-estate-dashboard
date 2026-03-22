# Real Estate Dashboard

Layered real-estate data pipeline (raw -> bronze -> silver -> gold) built with Python + Polars.

Current focus:
- Atlanta market analytics with hierarchical location modeling.
- Reusable monthly fact tables by source and location level.

## Setup

From repo root:

```bash
poetry install
```

Python requirement is defined in [`pyproject.toml`](pyproject.toml) (`>=3.11,<3.12`).

## Project Layout

```text
config/                         # dataset and scope configs
data/
  raw/                          # source snapshots (manual + FRED extraction)
  bronze/                       # normalized raw parquet partitions
  silver/                       # cleaned/reshaped parquet partitions
  gold/                         # dimensional + fact outputs
  logs/                         # bronze/silver/gold run logs
src/real_estate_dashboard/
  extract/fred/                 # FRED extraction
  bronze/                       # bronze pipeline
  silver/                       # silver pipeline
  gold/                         # gold transforms, validation, runner
tests/                          # unit tests
```

## Raw Data Ingestion

### FRED (automated)

Set API key in `.env`:

```bash
FRED_API_KEY=your_api_key_here
```

Run:

```bash
PYTHONPATH=src poetry run python -m real_estate_dashboard.extract.fred.fetch_fred_series
```

Writes JSON snapshots to:

```text
data/raw/fred/<dataset>/snapshot_date=YYYY-MM-DD/
```

### Zillow / Redfin (manual)

Place files under configured raw directories (see [`config/bronze_datasets.yaml`](config/bronze_datasets.yaml)).

Configured datasets include:
- Zillow: `city_zori`, `city_zori_nsa`, `metro_zori`, `metro_zori_nsa`, `county_zori`, `county_zori_nsa`, `city_zhvi`, `metro_zhvi`, `county_zhvi`
- Redfin: `city_market_tracker`, `metro_market_tracker`, `county_market_tracker`
- FRED: `mortgage_rates`, `hpi`, `active_listing_count`

## Bronze Pipeline

Run all:

```bash
PYTHONPATH=src poetry run python -m real_estate_dashboard.bronze.bronze_runner --snapshot-date 2026-03-21
```

Run one dataset:

```bash
PYTHONPATH=src poetry run python -m real_estate_dashboard.bronze.bronze_runner --snapshot-date 2026-03-21 --dataset county_market_tracker
```

Behavior:
- Reads `config/bronze_datasets.yaml`.
- Writes partitioned parquet: `data/bronze/<source_system>/<source_dataset>/snapshot_date=YYYY-MM-DD/`
- Idempotent per dataset+snapshot_date (existing partition -> skip).
- Uses staging + promote write flow to avoid partial publishes.
- Snapshot date must be `YYYY-MM-DD`.

Logs:

```text
data/logs/bronze_runs/
```

## Silver Pipeline

Run all:

```bash
PYTHONPATH=src poetry run python -m real_estate_dashboard.silver.silver_runner --snapshot-date 2026-03-21
```

Run one dataset:

```bash
PYTHONPATH=src poetry run python -m real_estate_dashboard.silver.silver_runner --snapshot-date 2026-03-21 --dataset metro_zori_nsa
```

Behavior:
- Reads `config/silver_datasets.yaml`.
- Applies per-dataset cleanup and reshape (`none`/`melt`), type casting, and validation.
- Writes: `data/silver/<source_system>/<source_dataset>/snapshot_date=YYYY-MM-DD/`

Logs:

```text
data/logs/silver_runs/
```

## Gold Pipeline

Run all:

```bash
PYTHONPATH=src poetry run python -m real_estate_dashboard.gold.gold_runner --snapshot-date 2026-03-21
```

Run one dataset:

```bash
PYTHONPATH=src poetry run python -m real_estate_dashboard.gold.gold_runner --snapshot-date 2026-03-21 --dataset dim_location
PYTHONPATH=src poetry run python -m real_estate_dashboard.gold.gold_runner --snapshot-date 2026-03-21 --dataset fact_zillow_zori_city_monthly
```

Behavior:
- Reads dataset definitions from [`config/gold_datasets.yaml`](config/gold_datasets.yaml).
- Reads location scope from [`config/gold_location_scope.yaml`](config/gold_location_scope.yaml).
- Supports dependencies on both silver inputs and previously-built gold datasets.
- Idempotent partition output with staging/promotion.
- Writes: `data/gold/<gold_dataset>/snapshot_date=YYYY-MM-DD/`

Logs:

```text
data/logs/gold_runs/
```

### Gold Model (Current)

Dimensions:
- `dim_location`
- `dim_date`

Fact tables:
- Redfin monthly facts by level: metro/county/city/custom_region with `seasonal_adj_flag` (`SA`/`NSA`)
- Zillow ZHVI monthly facts by level: metro/county/city/custom_region
- Zillow ZORI monthly facts by level: metro/county/city/custom_region with `seasonal_adj_flag` (`SA`/`NSA`)
- FRED monthly mortgage fact: `fact_fred_mortgage_rates_monthly`

## Run Order

For a new snapshot date, run in order:

```bash
PYTHONPATH=src poetry run python -m real_estate_dashboard.bronze.bronze_runner --snapshot-date YYYY-MM-DD
PYTHONPATH=src poetry run python -m real_estate_dashboard.silver.silver_runner --snapshot-date YYYY-MM-DD
PYTHONPATH=src poetry run python -m real_estate_dashboard.gold.gold_runner --snapshot-date YYYY-MM-DD
```

## Testing

Run all tests:

```bash
poetry run python -m unittest discover -s tests -v
```

Run a subset:

```bash
poetry run python -m unittest tests.test_gold_transforms -v
poetry run python -m unittest tests.test_gold_pipeline -v
```
