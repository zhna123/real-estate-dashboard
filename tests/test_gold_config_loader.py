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

from real_estate_dashboard.gold.config_loader import load_gold_config, load_gold_location_scope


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

    def test_fact_dataset_entries_parse_with_expected_source_refs(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            config_path = Path(temp_dir) / "gold.yaml"
            payload = {
                "datasets": [
                    {
                        "gold_dataset": "fact_redfin_city_monthly",
                        "grain": "location_key_month_end",
                        "sources": [
                            {
                                "source_system": "redfin",
                                "source_dataset": "city_market_tracker",
                                "required_columns": ["period_end", "region", "is_seasonally_adjusted"],
                            },
                            {
                                "source_system": "gold",
                                "source_dataset": "dim_location",
                                "required_columns": ["location_key", "location_level", "location_name"],
                            },
                        ],
                        "atlanta_filters": {},
                        "unique_key_columns": ["location_key", "month_end"],
                        "required_non_null_columns": ["location_key", "month_end", "_meta_source_system", "_meta_source_dataset"],
                    },
                    {
                        "gold_dataset": "gold_atl_market_overview_monthly",
                        "grain": "month_end",
                        "sources": [
                            {
                                "source_system": "gold",
                                "source_dataset": "fact_redfin_metro_monthly",
                                "required_columns": ["month_end", "median_sale_price"],
                            },
                            {
                                "source_system": "gold",
                                "source_dataset": "fact_zillow_zhvi_metro_monthly",
                                "required_columns": ["month_end", "zhvi"],
                            },
                            {
                                "source_system": "gold",
                                "source_dataset": "fact_zillow_zori_metro_monthly",
                                "required_columns": ["month_end", "zori"],
                            },
                            {
                                "source_system": "gold",
                                "source_dataset": "fact_fred_mortgage_rates_monthly",
                                "required_columns": ["month_end", "mortgage_rate_monthly_avg"],
                            },
                        ],
                        "atlanta_filters": {},
                        "unique_key_columns": ["month_end"],
                        "required_non_null_columns": ["month_end", "market_name", "market_code", "mortgage_rate_monthly_avg"],
                    },
                ]
            }
            config_path.write_text(yaml.safe_dump(payload), encoding="utf-8")

            loaded = load_gold_config(config_path)
            self.assertEqual(2, len(loaded))
            self.assertIn(("redfin", "city_market_tracker"), {(s.source_system, s.source_dataset) for s in loaded[0].sources})
            self.assertIn(("gold", "dim_location"), {(s.source_system, s.source_dataset) for s in loaded[0].sources})
            self.assertTrue(all(source.source_system == "gold" for source in loaded[1].sources))

    def test_dim_dataset_missing_atlanta_filters_has_actionable_error(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            config_path = Path(temp_dir) / "gold.yaml"
            payload = {
                "datasets": [
                    {
                        "gold_dataset": "dim_location",
                        "grain": "location_key",
                        "sources": [
                            {
                                "source_system": "redfin",
                                "source_dataset": "metro_market_tracker",
                                "required_columns": ["region"],
                            }
                        ],
                    }
                ]
            }
            config_path.write_text(yaml.safe_dump(payload), encoding="utf-8")

            with self.assertRaisesRegex(
                ValueError,
                r"dataset\[0\] \(dim_location\): missing required field 'atlanta_filters'",
            ):
                load_gold_config(config_path)

    def test_fact_dataset_missing_sources_has_actionable_error(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            config_path = Path(temp_dir) / "gold.yaml"
            payload = {
                "datasets": [
                    {
                        "gold_dataset": "fact_redfin_city_monthly",
                        "grain": "location_key_month_end",
                        "atlanta_filters": {},
                    }
                ]
            }
            config_path.write_text(yaml.safe_dump(payload), encoding="utf-8")

            with self.assertRaisesRegex(
                ValueError,
                r"dataset\[0\] \(fact_redfin_city_monthly\): missing required field 'sources'",
            ):
                load_gold_config(config_path)


class GoldLocationScopeLoaderTests(unittest.TestCase):
    def test_load_gold_location_scope_success(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            config_path = Path(temp_dir) / "gold_location_scope.yaml"
            payload = {
                "scope_name": "atlanta_hierarchy_v1",
                "metro_focus": {
                    "name": "Atlanta Metro",
                    "state": "GA",
                    "redfin_region": "Atlanta, GA metro area",
                    "zillow_regionname": "Atlanta, GA",
                    "zillow_regiontype": "msa",
                    "market_code": "12060",
                },
                "counties_focus": [
                    {
                        "canonical_county_name": "Gwinnett County",
                        "state": "GA",
                        "aliases": ["Gwinnett County", "Gwinnett County, GA"],
                    }
                ],
                "cities_focus": [
                    {
                        "canonical_city_name": "Alpharetta",
                        "state": "GA",
                        "expected_county": "North Fulton",
                    }
                ],
                "custom_regions": [
                    {
                        "custom_region_id": "north_fulton",
                        "custom_region_name": "North Fulton",
                        "definition_version": "2026-03-21",
                        "member_cities": ["Alpharetta", "Johns Creek"],
                        "aggregation_method": "city_mean",
                    }
                ],
            }
            config_path.write_text(yaml.safe_dump(payload), encoding="utf-8")

            loaded = load_gold_location_scope(config_path)
            self.assertEqual("atlanta_hierarchy_v1", loaded.scope_name)
            self.assertEqual("12060", loaded.metro_focus.market_code)
            self.assertEqual(("Alpharetta", "Johns Creek"), loaded.custom_regions[0].member_cities)

    def test_load_gold_location_scope_missing_custom_regions_key_raises(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            config_path = Path(temp_dir) / "gold_location_scope.yaml"
            payload = {
                "scope_name": "atlanta_hierarchy_v1",
                "metro_focus": {
                    "name": "Atlanta Metro",
                    "state": "GA",
                    "redfin_region": "Atlanta, GA metro area",
                    "zillow_regionname": "Atlanta, GA",
                    "zillow_regiontype": "msa",
                    "market_code": "12060",
                },
                "counties_focus": [
                    {
                        "canonical_county_name": "Gwinnett County",
                        "state": "GA",
                        "aliases": ["Gwinnett County", "Gwinnett County, GA"],
                    }
                ],
                "cities_focus": [
                    {
                        "canonical_city_name": "Alpharetta",
                        "state": "GA",
                        "expected_county": "North Fulton",
                    }
                ],
            }
            config_path.write_text(yaml.safe_dump(payload), encoding="utf-8")

            with self.assertRaisesRegex(
                ValueError,
                r"missing required key 'custom_regions'",
            ):
                load_gold_location_scope(config_path)

    def test_load_gold_location_scope_empty_member_cities_raises(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            config_path = Path(temp_dir) / "gold_location_scope.yaml"
            payload = {
                "scope_name": "atlanta_hierarchy_v1",
                "metro_focus": {
                    "name": "Atlanta Metro",
                    "state": "GA",
                    "redfin_region": "Atlanta, GA metro area",
                    "zillow_regionname": "Atlanta, GA",
                    "zillow_regiontype": "msa",
                    "market_code": "12060",
                },
                "counties_focus": [
                    {
                        "canonical_county_name": "Gwinnett County",
                        "state": "GA",
                        "aliases": ["Gwinnett County", "Gwinnett County, GA"],
                    }
                ],
                "cities_focus": [
                    {
                        "canonical_city_name": "Alpharetta",
                        "state": "GA",
                        "expected_county": "North Fulton",
                    }
                ],
                "custom_regions": [
                    {
                        "custom_region_id": "north_fulton",
                        "custom_region_name": "North Fulton",
                        "definition_version": "2026-03-21",
                        "member_cities": [],
                        "aggregation_method": "city_mean",
                    }
                ],
            }
            config_path.write_text(yaml.safe_dump(payload), encoding="utf-8")

            with self.assertRaisesRegex(
                ValueError,
                r"custom_regions\[0\]\.member_cities' must be a non-empty list",
            ):
                load_gold_location_scope(config_path)


if __name__ == "__main__":
    unittest.main()
