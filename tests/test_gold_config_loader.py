from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from real_estate_dashboard.gold.config_loader import load_gold_config


class GoldConfigLoaderTests(unittest.TestCase):
    def test_loads_both_sa_and_nsa_gold_datasets(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            config_path = Path(temp_dir) / "gold.yaml"
            payload = {
                "datasets": [
                    {
                        "gold_dataset": "gold_atl_market_overview_monthly",
                        "grain": "month_end",
                        "sources": [
                            {
                                "source_system": "redfin",
                                "source_dataset": "metro_market_tracker",
                                "required_columns": ["period_end", "region", "property_type", "is_seasonally_adjusted"],
                            },
                            {
                                "source_system": "zillow",
                                "source_dataset": "metro_zhvi",
                                "required_columns": ["period_end", "regionname", "regiontype", "statename", "zhvi"],
                            },
                            {
                                "source_system": "zillow",
                                "source_dataset": "metro_zori",
                                "required_columns": ["period_end", "regionname", "regiontype", "statename", "zori"],
                            },
                            {
                                "source_system": "fred",
                                "source_dataset": "mortgage_rates",
                                "required_columns": ["date", "value"],
                            },
                        ],
                        "atlanta_filters": {
                            "redfin_metro_market_tracker": {
                                "region": "Atlanta, GA metro area",
                                "property_type": "All Residential",
                                "is_seasonally_adjusted": "true",
                            },
                            "zillow_metro": {
                                "regionname": "Atlanta, GA",
                                "regiontype": "msa",
                                "statename": "GA",
                            },
                        },
                        "score_thresholds": {"inventory_yoy_high": 0.1},
                        "unique_key_columns": ["month_end"],
                        "required_non_null_columns": ["month_end", "market_name", "market_code", "mortgage_rate_monthly_avg"],
                    },
                    {
                        "gold_dataset": "gold_atl_market_overview_monthly_nsa",
                        "grain": "month_end",
                        "sources": [
                            {
                                "source_system": "redfin",
                                "source_dataset": "metro_market_tracker",
                                "required_columns": ["period_end", "region", "property_type", "is_seasonally_adjusted"],
                            },
                            {
                                "source_system": "zillow",
                                "source_dataset": "metro_zhvi",
                                "required_columns": ["period_end", "regionname", "regiontype", "statename", "zhvi"],
                            },
                            {
                                "source_system": "zillow",
                                "source_dataset": "metro_zori_nsa",
                                "required_columns": ["period_end", "regionname", "regiontype", "statename", "zori"],
                            },
                            {
                                "source_system": "fred",
                                "source_dataset": "mortgage_rates",
                                "required_columns": ["date", "value"],
                            },
                        ],
                        "atlanta_filters": {
                            "redfin_metro_market_tracker": {
                                "region": "Atlanta, GA metro area",
                                "property_type": "All Residential",
                                "is_seasonally_adjusted": "false",
                            },
                            "zillow_metro": {
                                "regionname": "Atlanta, GA",
                                "regiontype": "msa",
                                "statename": "GA",
                            },
                        },
                        "score_thresholds": {"inventory_yoy_high": 0.1},
                        "unique_key_columns": ["month_end"],
                        "required_non_null_columns": ["month_end", "market_name", "market_code", "mortgage_rate_monthly_avg"],
                    },
                ]
            }
            config_path.write_text(yaml.safe_dump(payload), encoding="utf-8")

            loaded = load_gold_config(config_path)
            self.assertEqual(2, len(loaded))
            self.assertEqual(
                ["gold_atl_market_overview_monthly", "gold_atl_market_overview_monthly_nsa"],
                [dataset.gold_dataset for dataset in loaded],
            )
            nsa_dataset = loaded[1]
            self.assertIn(
                ("zillow", "metro_zori_nsa"),
                {(source.source_system, source.source_dataset) for source in nsa_dataset.sources},
            )

    def test_missing_gold_dataset_has_actionable_error(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            config_path = Path(temp_dir) / "gold.yaml"
            payload = {
                "datasets": [
                    {
                        "grain": "month_end",
                        "sources": [],
                        "atlanta_filters": {},
                        "score_thresholds": {},
                    }
                ]
            }
            config_path.write_text(yaml.safe_dump(payload), encoding="utf-8")

            with self.assertRaisesRegex(
                ValueError,
                r"dataset\[0\] \(<unknown>\): missing required field 'gold_dataset'",
            ):
                load_gold_config(config_path)

    def test_invalid_sources_shape_has_actionable_error(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            config_path = Path(temp_dir) / "gold.yaml"
            payload = {
                "datasets": [
                    {
                        "gold_dataset": "gold_atl_market_overview_monthly",
                        "grain": "month_end",
                        "sources": "redfin.metro_market_tracker",
                        "atlanta_filters": {},
                        "score_thresholds": {},
                    }
                ]
            }
            config_path.write_text(yaml.safe_dump(payload), encoding="utf-8")

            with self.assertRaisesRegex(ValueError, r"'sources' must be a list of mappings"):
                load_gold_config(config_path)

    def test_invalid_score_thresholds_type_has_actionable_error(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            config_path = Path(temp_dir) / "gold.yaml"
            payload = {
                "datasets": [
                    {
                        "gold_dataset": "gold_atl_market_overview_monthly",
                        "grain": "month_end",
                        "sources": [
                            {
                                "source_system": "redfin",
                                "source_dataset": "metro_market_tracker",
                                "required_columns": ["period_end"],
                            }
                        ],
                        "atlanta_filters": {"redfin_metro_market_tracker": {"region": "Atlanta, GA metro area"}},
                        "score_thresholds": {"inventory_yoy_high": "not_numeric"},
                    }
                ]
            }
            config_path.write_text(yaml.safe_dump(payload), encoding="utf-8")

            with self.assertRaisesRegex(ValueError, r"score_thresholds.inventory_yoy_high must be numeric"):
                load_gold_config(config_path)

    def test_validation_keys_parse_and_validate(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            config_path = Path(temp_dir) / "gold.yaml"
            payload = {
                "datasets": [
                    {
                        "gold_dataset": "gold_atl_market_overview_monthly",
                        "grain": "month_end",
                        "sources": [
                            {
                                "source_system": "redfin",
                                "source_dataset": "metro_market_tracker",
                                "required_columns": ["period_end"],
                            }
                        ],
                        "atlanta_filters": {"redfin_metro_market_tracker": {"region": "Atlanta, GA metro area"}},
                        "score_thresholds": {"inventory_yoy_high": 0.1},
                        "unique_key_columns": ["month_end"],
                        "required_non_null_columns": ["month_end", "market_name"],
                    }
                ]
            }
            config_path.write_text(yaml.safe_dump(payload), encoding="utf-8")

            loaded = load_gold_config(config_path)
            self.assertEqual(("month_end",), loaded[0].unique_key_columns)
            self.assertEqual(("month_end", "market_name"), loaded[0].required_non_null_columns)

    def test_score_thresholds_optional_and_defaults_to_empty_dict(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            config_path = Path(temp_dir) / "gold.yaml"
            payload = {
                "datasets": [
                    {
                        "gold_dataset": "gold_atl_market_overview_monthly",
                        "grain": "month_end",
                        "sources": [
                            {
                                "source_system": "redfin",
                                "source_dataset": "metro_market_tracker",
                                "required_columns": ["period_end"],
                            }
                        ],
                        "atlanta_filters": {"redfin_metro_market_tracker": {"region": "Atlanta, GA metro area"}},
                    }
                ]
            }
            config_path.write_text(yaml.safe_dump(payload), encoding="utf-8")

            loaded = load_gold_config(config_path)
            self.assertEqual({}, loaded[0].score_thresholds)

    def test_nsa_source_required_columns_type_error_is_actionable(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            config_path = Path(temp_dir) / "gold.yaml"
            payload = {
                "datasets": [
                    {
                        "gold_dataset": "gold_atl_market_overview_monthly",
                        "grain": "month_end",
                        "sources": [
                            {
                                "source_system": "redfin",
                                "source_dataset": "metro_market_tracker",
                                "required_columns": ["period_end"],
                            }
                        ],
                        "atlanta_filters": {"redfin_metro_market_tracker": {"region": "Atlanta, GA metro area"}},
                        "score_thresholds": {"inventory_yoy_high": 0.1},
                    },
                    {
                        "gold_dataset": "gold_atl_market_overview_monthly_nsa",
                        "grain": "month_end",
                        "sources": [
                            {
                                "source_system": "redfin",
                                "source_dataset": "metro_market_tracker",
                                "required_columns": ["period_end"],
                            },
                            {
                                "source_system": "zillow",
                                "source_dataset": "metro_zori_nsa",
                                "required_columns": "period_end",
                            },
                        ],
                        "atlanta_filters": {"redfin_metro_market_tracker": {"region": "Atlanta, GA metro area"}},
                        "score_thresholds": {"inventory_yoy_high": 0.1},
                    },
                ]
            }
            config_path.write_text(yaml.safe_dump(payload), encoding="utf-8")

            with self.assertRaisesRegex(
                ValueError,
                r"dataset\[1\] \(gold_atl_market_overview_monthly_nsa\): "
                r"'sources\[1\]\.required_columns' must be a list of strings",
            ):
                load_gold_config(config_path)


if __name__ == "__main__":
    unittest.main()
