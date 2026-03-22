from __future__ import annotations

import datetime as dt
import sys
import unittest
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from real_estate_dashboard.gold.config_loader import GoldDatasetConfig, GoldSourceRef
from real_estate_dashboard.gold.transforms import run_gold_transforms


def _dataset_config(gold_dataset: str, sources: tuple[GoldSourceRef, ...], grain: str = "month_end") -> GoldDatasetConfig:
    return GoldDatasetConfig(
        gold_dataset=gold_dataset,
        grain=grain,
        sources=sources,
        atlanta_filters={},
    )


class GoldTransformTests(unittest.TestCase):
    def test_redfin_fact_outputs_sa_and_nsa_rows(self) -> None:
        dataset_config = _dataset_config(
            "fact_redfin_metro_monthly",
            (
                GoldSourceRef("redfin", "metro_market_tracker", ("period_end", "is_seasonally_adjusted", "region", "state_code", "property_type")),
                GoldSourceRef("gold", "dim_location", ("location_key", "location_level", "location_name")),
            ),
            grain="location_key_month_end",
        )
        month = dt.datetime(2025, 1, 31)
        inputs = {
            "redfin.metro_market_tracker": pl.DataFrame(
                [
                    {
                        "period_end": month,
                        "region": "Atlanta, GA metro area",
                        "state_code": "GA",
                        "property_type": "All Residential",
                        "is_seasonally_adjusted": "true",
                        "median_sale_price": 400000.0,
                        "median_sale_price_yoy": 0.02,
                        "median_dom": 30.0,
                        "inventory": 100.0,
                        "months_of_supply": 3.0,
                        "avg_sale_to_list": 0.99,
                    },
                    {
                        "period_end": month,
                        "region": "Atlanta, GA metro area",
                        "state_code": "GA",
                        "property_type": "All Residential",
                        "is_seasonally_adjusted": "false",
                        "median_sale_price": 900000.0,
                        "median_sale_price_yoy": 0.80,
                        "median_dom": 5.0,
                        "inventory": 5.0,
                        "months_of_supply": 0.5,
                        "avg_sale_to_list": 1.2,
                    },
                ]
            ),
            "gold.dim_location": pl.DataFrame(
                {
                    "location_key": ["metro|ga|atlanta metro"],
                    "location_level": ["metro"],
                    "location_name": ["Atlanta Metro"],
                    "state": ["GA"],
                    "market_code": ["12060"],
                    "parent_metro_key": [None],
                    "parent_county_key": [None],
                    "custom_region_id": [None],
                    "custom_region_name": [None],
                    "is_focus_location": [True],
                }
            ),
        }

        result = run_gold_transforms(inputs, dataset_config)
        self.assertEqual(2, result.height)
        by_flag = {row["seasonal_adj_flag"]: row for row in result.iter_rows(named=True)}
        self.assertEqual({"SA", "NSA"}, set(by_flag.keys()))
        self.assertAlmostEqual(400000.0, by_flag["SA"]["median_sale_price"], places=6)
        self.assertAlmostEqual(900000.0, by_flag["NSA"]["median_sale_price"], places=6)

    def test_redfin_fact_normalizes_mixed_case_seasonality_values(self) -> None:
        dataset_config = _dataset_config(
            "fact_redfin_metro_monthly",
            (
                GoldSourceRef("redfin", "metro_market_tracker", ("period_end", "is_seasonally_adjusted", "region", "state_code", "property_type")),
                GoldSourceRef("gold", "dim_location", ("location_key", "location_level", "location_name")),
            ),
            grain="location_key_month_end",
        )
        month = dt.datetime(2025, 1, 31)
        inputs = {
            "redfin.metro_market_tracker": pl.DataFrame(
                [
                    {
                        "period_end": month,
                        "region": "Atlanta, GA metro area",
                        "state_code": "GA",
                        "property_type": "All Residential",
                        "is_seasonally_adjusted": "TRUE",
                        "median_sale_price": 400000.0,
                        "median_sale_price_yoy": 0.02,
                        "median_dom": 30.0,
                        "inventory": 100.0,
                        "months_of_supply": 3.0,
                        "avg_sale_to_list": 0.99,
                    },
                    {
                        "period_end": month,
                        "region": "Atlanta, GA metro area",
                        "state_code": "GA",
                        "property_type": "All Residential",
                        "is_seasonally_adjusted": "false",
                        "median_sale_price": 450000.0,
                        "median_sale_price_yoy": 0.05,
                        "median_dom": 35.0,
                        "inventory": 110.0,
                        "months_of_supply": 4.0,
                        "avg_sale_to_list": 0.97,
                    },
                ]
            ),
            "gold.dim_location": pl.DataFrame(
                {
                    "location_key": ["metro|ga|atlanta metro"],
                    "location_level": ["metro"],
                    "location_name": ["Atlanta Metro"],
                    "state": ["GA"],
                    "market_code": ["12060"],
                    "parent_metro_key": [None],
                    "parent_county_key": [None],
                    "custom_region_id": [None],
                    "custom_region_name": [None],
                    "is_focus_location": [True],
                }
            ),
        }

        result = run_gold_transforms(inputs, dataset_config)
        by_flag = {row["seasonal_adj_flag"]: row for row in result.iter_rows(named=True)}
        self.assertEqual({"SA", "NSA"}, set(by_flag.keys()))
        self.assertAlmostEqual(400000.0, by_flag["SA"]["median_sale_price"], places=6)
        self.assertAlmostEqual(450000.0, by_flag["NSA"]["median_sale_price"], places=6)

    def test_custom_region_fact_aggregates_configured_member_cities_only(self) -> None:
        dataset_config = _dataset_config(
            "fact_zillow_zori_custom_region_monthly",
            (
                GoldSourceRef("zillow", "city_zori", ("period_end", "regionname", "regiontype", "statename", "metro", "zori")),
                GoldSourceRef("zillow", "city_zori_nsa", ("period_end", "regionname", "regiontype", "statename", "metro", "zori")),
                GoldSourceRef("gold", "dim_location", ("location_key", "location_level", "location_name", "custom_region_id")),
            ),
            grain="location_key_month_end",
        )
        month = dt.datetime(2025, 1, 31)
        inputs = {
            "zillow.city_zori": pl.DataFrame(
                [
                    {
                        "period_end": month,
                        "regionname": "Alpharetta",
                        "countyname": "Fulton County",
                        "regiontype": "city",
                        "statename": "GA",
                        "metro": "Atlanta-Sandy Springs-Alpharetta, GA",
                        "zori": 2200.0,
                    },
                    {
                        "period_end": month,
                        "regionname": "Johns Creek",
                        "countyname": "Fulton County",
                        "regiontype": "city",
                        "statename": "GA",
                        "metro": "Atlanta-Sandy Springs-Alpharetta, GA",
                        "zori": 2300.0,
                    },
                    {
                        "period_end": month,
                        "regionname": "Duluth",
                        "countyname": "Gwinnett County",
                        "regiontype": "city",
                        "statename": "GA",
                        "metro": "Atlanta-Sandy Springs-Alpharetta, GA",
                        "zori": 1800.0,
                    },
                ]
            ),
            "zillow.city_zori_nsa": pl.DataFrame(
                [
                    {
                        "period_end": month,
                        "regionname": "Alpharetta",
                        "countyname": "Fulton County",
                        "regiontype": "city",
                        "statename": "GA",
                        "metro": "Atlanta-Sandy Springs-Alpharetta, GA",
                        "zori": 2100.0,
                    },
                    {
                        "period_end": month,
                        "regionname": "Johns Creek",
                        "countyname": "Fulton County",
                        "regiontype": "city",
                        "statename": "GA",
                        "metro": "Atlanta-Sandy Springs-Alpharetta, GA",
                        "zori": 2200.0,
                    },
                ]
            ),
            "gold.dim_location": pl.DataFrame(
                {
                    "location_key": [
                        "city_county|ga|alpharetta|fulton",
                        "city_county|ga|johns creek|fulton",
                        "city_county|ga|duluth|gwinnett",
                        "custom_region|ga|north fulton",
                    ],
                    "location_level": ["city_county", "city_county", "city_county", "custom_region"],
                    "hierarchy_level": ["city_county", "city_county", "city_county", "region"],
                    "location_name": ["Alpharetta", "Johns Creek", "Duluth", "North Fulton"],
                    "state": ["GA", "GA", "GA", "GA"],
                    "market_code": [None, None, None, None],
                    "parent_metro_key": ["metro|ga|atlanta metro"] * 4,
                    "parent_county_key": [None, None, None, None],
                    "city_name": ["Alpharetta", "Johns Creek", "Duluth", None],
                    "county_name": ["Fulton", "Fulton", "Gwinnett", None],
                    "city_county_key": ["Alpharetta|Fulton", "Johns Creek|Fulton", "Duluth|Gwinnett", None],
                    "display_name": ["Alpharetta (Fulton)", "Johns Creek (Fulton)", "Duluth (Gwinnett)", "North Fulton"],
                    "custom_region_id": ["north_fulton", "north_fulton", None, "north_fulton"],
                    "custom_region_name": ["North Fulton", "North Fulton", None, "North Fulton"],
                    "is_focus_location": [True, True, True, True],
                }
            ),
        }

        result = run_gold_transforms(inputs, dataset_config)
        self.assertEqual(2, result.height)
        by_flag = {row["seasonal_adj_flag"]: row for row in result.iter_rows(named=True)}
        self.assertEqual({"SA", "NSA"}, set(by_flag.keys()))
        self.assertEqual("custom_region|ga|north fulton", by_flag["SA"]["location_key"])
        self.assertEqual(2, by_flag["SA"]["member_city_count"])
        self.assertAlmostEqual((2200.0 + 2300.0) / 2.0, by_flag["SA"]["zori"], places=6)
        self.assertEqual(2, by_flag["NSA"]["member_city_count"])
        self.assertAlmostEqual((2100.0 + 2200.0) / 2.0, by_flag["NSA"]["zori"], places=6)

    def test_overview_dataset_is_not_supported_in_gold_transforms(self) -> None:
        dataset_config = _dataset_config(
            "gold_atl_market_overview_monthly",
            (GoldSourceRef("gold", "fact_redfin_metro_monthly", ("month_end",)),),
        )
        with self.assertRaisesRegex(ValueError, "Unsupported gold dataset transform"):
            run_gold_transforms({}, dataset_config)

    def test_dim_location_contains_focus_levels_and_unique_location_key(self) -> None:
        dataset_config = _dataset_config(
            "dim_location",
            (
                GoldSourceRef("redfin", "metro_market_tracker", ("region", "state_code", "property_type")),
                GoldSourceRef("redfin", "county_market_tracker", ("region", "state_code", "property_type", "parent_metro_region")),
                GoldSourceRef("zillow", "city_zhvi", ("regionname", "countyname", "regiontype", "statename", "metro")),
            ),
            grain="location_key",
        )
        inputs = {
            "redfin.metro_market_tracker": pl.DataFrame(
                {
                    "region": ["Atlanta, GA metro area"],
                    "state_code": ["GA"],
                    "property_type": ["All Residential"],
                }
            ),
            "redfin.county_market_tracker": pl.DataFrame(
                {
                    "region": ["Gwinnett County, GA", "Forsyth County, GA"],
                    "state_code": ["GA", "GA"],
                    "property_type": ["All Residential", "All Residential"],
                    "parent_metro_region": ["Atlanta, GA metro area", "Atlanta, GA metro area"],
                }
            ),
            "zillow.city_zhvi": pl.DataFrame(
                {
                    "regionname": ["Alpharetta", "Duluth", "Cumming"],
                    "countyname": ["Fulton County", "Gwinnett County", "Forsyth County"],
                    "regiontype": ["city", "city", "city"],
                    "statename": ["GA", "GA", "GA"],
                    "metro": ["Atlanta, GA", "Atlanta, GA", "Atlanta, GA"],
                }
            ),
        }

        result = run_gold_transforms(inputs, dataset_config)
        self.assertTrue(result.get_column("location_key").is_unique().all())
        self.assertEqual({"metro", "county", "city_county", "custom_region"}, set(result.get_column("location_level").unique()))

    def test_dim_location_hierarchy_links_are_present(self) -> None:
        dataset_config = _dataset_config(
            "dim_location",
            (
                GoldSourceRef("redfin", "metro_market_tracker", ("region", "state_code", "property_type")),
                GoldSourceRef("redfin", "county_market_tracker", ("region", "state_code", "property_type", "parent_metro_region")),
                GoldSourceRef("zillow", "city_zhvi", ("regionname", "countyname", "regiontype", "statename", "metro")),
            ),
            grain="location_key",
        )
        inputs = {
            "redfin.metro_market_tracker": pl.DataFrame(
                {"region": ["Atlanta, GA metro area"], "state_code": ["GA"], "property_type": ["All Residential"]}
            ),
            "redfin.county_market_tracker": pl.DataFrame(
                {
                    "region": ["Gwinnett County, GA", "Forsyth County, GA", "North Fulton"],
                    "state_code": ["GA", "GA", "GA"],
                    "property_type": ["All Residential", "All Residential", "All Residential"],
                    "parent_metro_region": ["Atlanta, GA metro area", "Atlanta, GA metro area", "Atlanta, GA metro area"],
                }
            ),
            "zillow.city_zhvi": pl.DataFrame(
                {
                    "regionname": ["Alpharetta", "Duluth", "Cumming", "Buford"],
                    "countyname": ["Fulton County", "Gwinnett County", "Forsyth County", "Hall County"],
                    "regiontype": ["city", "city", "city", "city"],
                    "statename": ["GA", "GA", "GA", "GA"],
                    "metro": ["Atlanta, GA", "Atlanta, GA", "Atlanta, GA", "Atlanta, GA"],
                }
            ),
        }

        result = run_gold_transforms(inputs, dataset_config)
        metro_key = result.filter(pl.col("location_level") == "metro").row(0, named=True)["location_key"]

        county_rows = result.filter(pl.col("location_level") == "county")
        self.assertTrue((county_rows.get_column("parent_metro_key") == metro_key).all())
        self.assertGreaterEqual(county_rows.height, 2)

        city_rows = result.filter(pl.col("location_level") == "city_county")
        self.assertTrue(city_rows.get_column("parent_metro_key").is_not_null().all())
        self.assertGreaterEqual(city_rows.height, 4)
        self.assertIn("North Fulton", result.filter(pl.col("location_level") == "custom_region").get_column("location_name").to_list())

    def test_redfin_fact_schema_includes_keys_metrics_and_meta(self) -> None:
        dataset_config = _dataset_config(
            "fact_redfin_city_monthly",
            (
                GoldSourceRef("redfin", "city_market_tracker", ("period_end", "region", "state_code", "property_type", "parent_metro_region", "is_seasonally_adjusted")),
                GoldSourceRef("gold", "dim_location", ("location_key", "location_level", "location_name")),
            ),
            grain="location_key_month_end",
        )
        month = dt.datetime(2025, 1, 31)
        inputs = {
            "redfin.city_market_tracker": pl.DataFrame(
                [
                    {
                        "period_end": month,
                        "region": "Alpharetta",
                        "state_code": "GA",
                        "property_type": "All Residential",
                        "parent_metro_region": "Atlanta, GA metro area",
                        "is_seasonally_adjusted": "true",
                        "median_sale_price": 550000.0,
                        "median_sale_price_yoy": 0.05,
                        "median_dom": 25.0,
                        "inventory": 60.0,
                        "months_of_supply": 2.0,
                        "avg_sale_to_list": 1.01,
                    }
                ]
            ),
            "gold.dim_location": pl.DataFrame(
                {
                    "location_key": ["city_county|ga|alpharetta|north fulton"],
                    "location_level": ["city_county"],
                    "hierarchy_level": ["city_county"],
                    "location_name": ["Alpharetta"],
                    "state": ["GA"],
                    "market_code": [None],
                    "parent_metro_key": ["metro|ga|atlanta metro"],
                    "parent_county_key": ["county|ga|north fulton"],
                    "city_name": ["Alpharetta"],
                    "county_name": ["North Fulton"],
                    "city_county_key": ["Alpharetta|North Fulton"],
                    "display_name": ["Alpharetta (North Fulton)"],
                    "custom_region_id": ["north_fulton"],
                    "custom_region_name": ["North Fulton"],
                    "is_focus_location": [True],
                }
            ),
        }

        result = run_gold_transforms(inputs, dataset_config)
        for column_name in (
            "location_key",
            "month_end",
            "seasonal_adj_flag",
            "median_sale_price",
            "median_sale_price_yoy",
            "median_dom",
            "inventory",
            "months_of_supply",
            "avg_sale_to_list",
            "_meta_source_system",
            "_meta_source_dataset",
        ):
            self.assertIn(column_name, result.columns)
        duplicate_count = (
            result.group_by(["location_key", "month_end", "seasonal_adj_flag"])
            .len()
            .filter(pl.col("len") > 1)
            .height
        )
        self.assertEqual(0, duplicate_count)

    def test_dim_date_has_one_row_per_month_and_expected_keys(self) -> None:
        dataset_config = _dataset_config(
            "dim_date",
            (
                GoldSourceRef("redfin", "metro_market_tracker", ("period_end",)),
                GoldSourceRef("fred", "mortgage_rates", ("date",)),
            ),
        )
        inputs = {
            "redfin.metro_market_tracker": pl.DataFrame(
                {
                    "period_end": [
                        dt.datetime(2025, 1, 15),
                        dt.datetime(2025, 1, 31),
                        dt.datetime(2025, 2, 28),
                    ]
                }
            ),
            "fred.mortgage_rates": pl.DataFrame(
                {
                    "date": [
                        dt.datetime(2025, 1, 5),
                        dt.datetime(2025, 2, 5),
                        dt.datetime(2025, 3, 5),
                    ]
                }
            ),
        }

        result = run_gold_transforms(inputs, dataset_config)
        self.assertTrue(result.get_column("month_end").is_unique().all())
        self.assertEqual([202501, 202502, 202503], result.get_column("date_key").to_list())


if __name__ == "__main__":
    unittest.main()
