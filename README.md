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
data/raw/zillow/metro_zori/snapshot_date=YYYY-MM-DD/
data/raw/redfin/city_market_tracker/snapshot_date=YYYY-MM-DD/
data/raw/redfin/metro_market_tracker/snapshot_date=YYYY-MM-DD/
```

Configured raw file patterns:

```text
data/raw/zillow/city_zori/snapshot_date=YYYY-MM-DD/*.csv
data/raw/zillow/metro_zori/snapshot_date=YYYY-MM-DD/*.csv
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

## Tests

Run tests with:

```bash
poetry run python -m unittest discover -s tests -v
```