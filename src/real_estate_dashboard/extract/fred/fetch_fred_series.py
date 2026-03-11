from __future__ import annotations

import json
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import httpx
import yaml
from dotenv import load_dotenv

load_dotenv()

FRED_API_URL = "https://api.stlouisfed.org/fred/series/observations"
FRED_API_VERSION = "v1"
DEFAULT_TIMEOUT_SECONDS = 30.0


@dataclass(frozen=True)
class FredSeriesConfig:
    name: str
    series_id: str
    geography: str
    frequency: str


def get_project_root() -> Path:
    return Path(__file__).resolve().parents[4]


def get_config_path() -> Path:
    return Path(__file__).with_name("fred_config.yml")


def get_output_root() -> Path:
    return get_project_root() / "data" / "raw" / "fred"


def load_series_configs(config_path: Path) -> list[FredSeriesConfig]:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    series_items = config.get("fred_series", {})

    return [
        FredSeriesConfig(
            name=name,
            series_id=details["series_id"],
            geography=details["geography"],
            frequency=details["frequency"],
        )
        for name, details in series_items.items()
    ]


def fetch_series(
    client: httpx.Client,
    series_config: FredSeriesConfig,
) -> tuple[dict, httpx.Response, dict]:
    api_key = os.getenv("FRED_API_KEY")
    if not api_key:
        raise ValueError("FRED_API_KEY is not set. Add it to .env")

    request_params = {
        "series_id": series_config.series_id,
        "file_type": "json",
    }
    response = client.get(
        FRED_API_URL,
        params={
            "api_key": api_key,
            **request_params,
        },
    )
    response.raise_for_status()
    return response.json(), response, request_params


def build_metadata(
    *,
    dataset_name: str,
    series_id: str,
    request_params: dict,
    extracted_at: datetime,
    response: httpx.Response,
    payload: dict,
    raw_file_name: str,
    pipeline_run_id: str,
) -> dict:
    content_type = response.headers.get("content-type", "").split(";", maxsplit=1)[0]

    return {
        "dataset_name": dataset_name,
        "source": "FRED",
        "api_version": FRED_API_VERSION,
        "series_id": series_id,
        "request_url": FRED_API_URL,
        "request_params": request_params,
        "extracted_at": extracted_at.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "status_code": response.status_code,
        "raw_file_name": raw_file_name,
        "content_type": content_type,
        "observation_count": len(payload.get("observations", [])),
        "pipeline_run_id": pipeline_run_id,
    }


def save_raw_response(
    output_root: Path,
    series_name: str,
    payload: dict,
    metadata: dict,
    raw_file_name: str,
) -> Path:
    series_output_dir = output_root / series_name
    series_output_dir.mkdir(parents=True, exist_ok=True)
    snapshot_path = series_output_dir / raw_file_name
    snapshot_metadata_path = series_output_dir / raw_file_name.replace(".json", ".meta.json")
    latest_path = series_output_dir / "latest.json"
    latest_metadata_path = series_output_dir / "latest.meta.json"
    serialized_payload = json.dumps(payload, indent=2)
    serialized_metadata = json.dumps(metadata, indent=2)
    snapshot_path.write_text(serialized_payload, encoding="utf-8")
    snapshot_metadata_path.write_text(serialized_metadata, encoding="utf-8")
    latest_path.write_text(serialized_payload, encoding="utf-8")
    latest_metadata_path.write_text(serialized_metadata, encoding="utf-8")
    return snapshot_path


def run() -> list[Path]:
    config_path = get_config_path()
    output_root = get_output_root()

    series_configs = load_series_configs(config_path)

    output_root.mkdir(parents=True, exist_ok=True)

    extracted_at = datetime.now(timezone.utc)
    raw_file_name = extracted_at.strftime("%Y-%m-%dT%H%M%S.json")
    pipeline_run_id = extracted_at.strftime("fred_%Y%m%d_%H%M%S")
    saved_paths: list[Path] = []
    with httpx.Client(timeout=DEFAULT_TIMEOUT_SECONDS) as client:
        for series_config in series_configs:
            payload, response, request_params = fetch_series(client=client, series_config=series_config)
            metadata = build_metadata(
                dataset_name=series_config.name,
                series_id=series_config.series_id,
                request_params=request_params,
                extracted_at=extracted_at,
                response=response,
                payload=payload,
                raw_file_name=raw_file_name,
                pipeline_run_id=pipeline_run_id,
            )
            saved_paths.append(
                save_raw_response(
                    output_root=output_root,
                    series_name=series_config.name,
                    payload=payload,
                    metadata=metadata,
                    raw_file_name=raw_file_name,
                )
            )

    return saved_paths


if __name__ == "__main__":
    for path in run():
        print(path)
