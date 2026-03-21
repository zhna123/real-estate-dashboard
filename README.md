# Real Estate Dashboard

Data pipeline project for collecting real-estate related raw data and:
1. build bronze-layer parquet outputs.
2. WIP

## Setup

From the repo root:

```bash
poetry install
```

## Raw Data Ingestion

### FRED (automated)

Set your API key in `.env`:

```bash
FRED_API_KEY=your_api_key_here
```

Run extraction:

```bash
PYTHONPATH=src poetry run python -m real_estate_dashboard.extract.fred.fetch_fred_series
```

This writes raw JSON snapshots to:

```text
data/raw/fred/<dataset>/snapshot_date=YYYY-MM-DD/
```

### Zillow and Redfin (manual for now)

Place downloaded files under:

```text
data/raw/zillow/city_zori/snapshot_date=YYYY-MM-DD/
data/raw/zillow/city_zori_nsa/snapshot_date=YYYY-MM-DD/
data/raw/zillow/metro_zori/snapshot_date=YYYY-MM-DD/
data/raw/zillow/metro_zori_nsa/snapshot_date=YYYY-MM-DD/
data/raw/redfin/city_market_tracker/snapshot_date=YYYY-MM-DD/
data/raw/redfin/metro_market_tracker/snapshot_date=YYYY-MM-DD/
```

Configured raw file patterns:

```text
data/raw/zillow/city_zori/snapshot_date=YYYY-MM-DD/*.csv
data/raw/zillow/city_zori_nsa/snapshot_date=YYYY-MM-DD/*.csv
data/raw/zillow/metro_zori/snapshot_date=YYYY-MM-DD/*.csv
data/raw/zillow/metro_zori_nsa/snapshot_date=YYYY-MM-DD/*.csv
data/raw/redfin/city_market_tracker/snapshot_date=YYYY-MM-DD/*.tsv*
data/raw/redfin/metro_market_tracker/snapshot_date=YYYY-MM-DD/*.tsv*
data/raw/fred/mortgage_rates/snapshot_date=YYYY-MM-DD/*.json
data/raw/fred/hpi/snapshot_date=YYYY-MM-DD/*.json
data/raw/fred/active_listing_count/snapshot_date=YYYY-MM-DD/*.json
```

## Bronze Pipeline

Run all configured datasets:

```bash
PYTHONPATH=src poetry run python -m real_estate_dashboard.bronze.bronze_runner --snapshot-date 2026-03-10
```

Run one dataset:

```bash
PYTHONPATH=src poetry run python -m real_estate_dashboard.bronze.bronze_runner --snapshot-date 2026-03-10 --dataset mortgage_rates
```

Valid dataset values for `--dataset`:

```text
city_zori
metro_zori
city_market_tracker
metro_market_tracker
mortgage_rates
hpi
active_listing_count
```

Behavior notes:

- Bronze uses partitioned output at `data/bronze/<source_system>/<source_dataset>/snapshot_date=YYYY-MM-DD/`.
- If a partition for the same dataset + snapshot date already exists, the run is skipped.
- Writes are staged first and only promoted on success, so failed runs do not publish partial partitions.
- `--snapshot-date` must be in `YYYY-MM-DD` format.

Run logs are written to:

```text
data/logs/bronze_runs/
```

## Silver Pipeline

The silver layer reads bronze parquet partitions and applies configurable, dataset-specific cleanup:

- column exclusion (`columns_drop`)
- optional reshape (`reshape.operation: none|melt`)
- date casting and inferred numeric casting (including numeric-looking object columns)
- conservative string standardization on inferred string columns (trim + collapse whitespace only)
- validation reporting for row counts, null counts, and duplicate key counts

Run all configured silver datasets:

```bash
PYTHONPATH=src poetry run python -m real_estate_dashboard.silver.silver_runner --snapshot-date 2026-03-10
```

Run one silver dataset:

```bash
PYTHONPATH=src poetry run python -m real_estate_dashboard.silver.silver_runner --snapshot-date 2026-03-10 --dataset mortgage_rates
```

Input/output path patterns:

```text
data/bronze/<source_system>/<source_dataset>/snapshot_date=YYYY-MM-DD/
data/silver/<source_system>/<source_dataset>/snapshot_date=YYYY-MM-DD/
```

Config file:

```text
config/silver_datasets.yaml
```

Run logs are written to:

```text
data/logs/silver_runs/
```

## Gold Pipeline

Run all configured gold datasets:

```bash
PYTHONPATH=src poetry run python -m real_estate_dashboard.gold.gold_runner --snapshot-date 2026-03-10
```

Run one gold dataset:

```bash
PYTHONPATH=src poetry run python -m real_estate_dashboard.gold.gold_runner --snapshot-date 2026-03-10 --dataset gold_atl_market_overview_monthly
PYTHONPATH=src poetry run python -m real_estate_dashboard.gold.gold_runner --snapshot-date 2026-03-10 --dataset gold_atl_market_overview_monthly_nsa
```

Input/output path patterns:

```text
data/silver/<source_system>/<source_dataset>/snapshot_date=YYYY-MM-DD/
data/gold/<gold_dataset>/snapshot_date=YYYY-MM-DD/
```

Run logs are written to:

```text
data/logs/gold_runs/
```

Behavior notes:

- Gold is idempotent: if the same output partition already exists, the run is skipped.
- Writes are staged and promoted only after successful transform + validation.
- Current gold dataset scope is Atlanta metro only with two monthly datasets:
  - `gold_atl_market_overview_monthly` (SA)
  - `gold_atl_market_overview_monthly_nsa` (NSA)
- Seasonality basis:
  - SA table uses SA Redfin + SA ZORI + SA ZHVI + FRED mortgage rates.
  - NSA table uses NSA Redfin + NSA ZORI + SA ZHVI + FRED mortgage rates.

## Tests

Run tests with:

```bash
poetry run python -m unittest discover -s tests -v
```
