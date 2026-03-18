from __future__ import annotations

import json
from pathlib import Path


def write_gold_run_log(log_root: Path, record: dict) -> Path:
    log_root.mkdir(parents=True, exist_ok=True)
    file_name = f"{record['run_id']}__gold__{record['gold_dataset']}__{record['status'].lower()}.json"
    log_path = log_root / file_name
    log_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    return log_path
