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


def _dataset_config_for_market(
    *,
    gold_dataset: str,
    zori_source_dataset: str,
    redfin_is_seasonally_adjusted: str,
) -> GoldDatasetConfig:
    return GoldDatasetConfig(
        gold_dataset=gold_dataset,
        grain="month_end",
        sources=(
            GoldSourceRef("redfin", "metro_market_tracker", ("period_end", "region", "property_type", "is_seasonally_adjusted")),
            GoldSourceRef("zillow", "metro_zhvi", ("period_end", "regionname", "regiontype", "statename", "zhvi")),
            GoldSourceRef("zillow", zori_source_dataset, ("period_end", "regionname", "regiontype", "statename", "zori")),
            GoldSourceRef("fred", "mortgage_rates", ("date", "value")),
        ),
        atlanta_filters={
            "redfin_metro_market_tracker": {
                "region": "Atlanta, GA metro area",
                "property_type": "All Residential",
                "is_seasonally_adjusted": redfin_is_seasonally_adjusted,
            },
            "zillow_metro": {
                "regionname": "Atlanta, GA",
                "regiontype": "msa",
                "statename": "GA",
            },
        },
    )


def _dataset_config() -> GoldDatasetConfig:
    return _dataset_config_for_market(
        gold_dataset="gold_atl_market_overview_monthly",
        zori_source_dataset="metro_zori",
        redfin_is_seasonally_adjusted="true",
    )


def _dataset_config_nsa() -> GoldDatasetConfig:
    return _dataset_config_for_market(
        gold_dataset="gold_atl_market_overview_monthly_nsa",
        zori_source_dataset="metro_zori_nsa",
        redfin_is_seasonally_adjusted="false",
    )


def _dataset_config_with_sources(sources: tuple[GoldSourceRef, ...]) -> GoldDatasetConfig:
    base = _dataset_config()
    return GoldDatasetConfig(
        gold_dataset=base.gold_dataset,
        grain=base.grain,
        sources=sources,
        atlanta_filters=base.atlanta_filters,
        unique_key_columns=base.unique_key_columns,
        required_non_null_columns=base.required_non_null_columns,
    )


class GoldTransformTests(unittest.TestCase):
    def test_atlanta_filters_keep_only_expected_rows(self) -> None:
        dates = [dt.datetime(2025, 1, 31), dt.datetime(2025, 2, 28)]
        redfin_rows: list[dict] = []
        zhvi_rows: list[dict] = []
        zori_rows: list[dict] = []
        for i, month_end in enumerate(dates):
            redfin_rows.extend(
                [
                    {
                        "period_end": month_end,
                        "region": "Atlanta, GA metro area",
                        "property_type": "All Residential",
                        "is_seasonally_adjusted": "true",
                        "median_sale_price": 400000 + i,
                        "median_sale_price_yoy": 0.02,
                        "median_dom": 30.0,
                        "inventory": 100.0,
                        "months_of_supply": 3.0,
                        "avg_sale_to_list": 0.99,
                    },
                    {
                        "period_end": month_end,
                        "region": "Austin, TX metro area",
                        "property_type": "All Residential",
                        "is_seasonally_adjusted": "true",
                        "median_sale_price": 900000,
                        "median_sale_price_yoy": 0.20,
                        "median_dom": 10.0,
                        "inventory": 10.0,
                        "months_of_supply": 1.0,
                        "avg_sale_to_list": 1.10,
                    },
                ]
            )
            zhvi_rows.extend(
                [
                    {
                        "period_end": month_end,
                        "regionname": "Atlanta, GA",
                        "regiontype": "msa",
                        "statename": "GA",
                        "zhvi": 300000 + i,
                    },
                    {
                        "period_end": month_end,
                        "regionname": "Austin, TX",
                        "regiontype": "msa",
                        "statename": "TX",
                        "zhvi": 999999,
                    },
                ]
            )
            zori_rows.extend(
                [
                    {
                        "period_end": month_end,
                        "regionname": "Atlanta, GA",
                        "regiontype": "msa",
                        "statename": "GA",
                        "zori": 2000 + i,
                    },
                    {
                        "period_end": month_end,
                        "regionname": "Austin, TX",
                        "regiontype": "msa",
                        "statename": "TX",
                        "zori": 4000,
                    },
                ]
            )

        inputs = {
            "redfin.metro_market_tracker": pl.DataFrame(redfin_rows),
            "zillow.metro_zhvi": pl.DataFrame(zhvi_rows),
            "zillow.metro_zori": pl.DataFrame(zori_rows),
            "fred.mortgage_rates": pl.DataFrame(
                [{"date": dates[0], "value": 6.0}, {"date": dates[1], "value": 6.1}]
            ),
        }

        result = run_gold_transforms(inputs, _dataset_config())

        self.assertEqual(2, result.height)
        self.assertTrue(result.get_column("month_end").is_unique().all())
        self.assertTrue((result.get_column("market_name") == "Atlanta Metro").all())

    def test_mortgage_weekly_to_monthly_average(self) -> None:
        month = dt.datetime(2025, 1, 31)
        next_month = dt.datetime(2025, 2, 28)
        inputs = {
            "redfin.metro_market_tracker": pl.DataFrame(
                [
                    {
                        "period_end": month,
                        "region": "Atlanta, GA metro area",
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
                        "period_end": next_month,
                        "region": "Atlanta, GA metro area",
                        "property_type": "All Residential",
                        "is_seasonally_adjusted": "true",
                        "median_sale_price": 401000.0,
                        "median_sale_price_yoy": 0.02,
                        "median_dom": 31.0,
                        "inventory": 101.0,
                        "months_of_supply": 3.0,
                        "avg_sale_to_list": 0.99,
                    },
                ]
            ),
            "zillow.metro_zhvi": pl.DataFrame(
                [
                    {"period_end": month, "regionname": "Atlanta, GA", "regiontype": "msa", "statename": "GA", "zhvi": 300000.0},
                    {"period_end": next_month, "regionname": "Atlanta, GA", "regiontype": "msa", "statename": "GA", "zhvi": 301000.0},
                ]
            ),
            "zillow.metro_zori": pl.DataFrame(
                [
                    {"period_end": month, "regionname": "Atlanta, GA", "regiontype": "msa", "statename": "GA", "zori": 2000.0},
                    {"period_end": next_month, "regionname": "Atlanta, GA", "regiontype": "msa", "statename": "GA", "zori": 2005.0},
                ]
            ),
            "fred.mortgage_rates": pl.DataFrame(
                [
                    {"date": dt.datetime(2025, 1, 5), "value": 6.0},
                    {"date": dt.datetime(2025, 1, 20), "value": 8.0},
                    {"date": dt.datetime(2025, 2, 5), "value": 7.0},
                ]
            ),
        }

        result = run_gold_transforms(inputs, _dataset_config())
        jan_row = result.filter(pl.col("month_end") == dt.datetime(2025, 1, 31)).row(0, named=True)
        self.assertAlmostEqual(7.0, jan_row["mortgage_rate_monthly_avg"], places=6)
        self.assertNotIn("fred_hpi", result.columns)
        self.assertNotIn("fred_active_listing_count", result.columns)

    def test_one_row_per_month_output_after_joins(self) -> None:
        dates = [dt.datetime(2025, 1, 31), dt.datetime(2025, 2, 28), dt.datetime(2025, 3, 31)]
        inputs = {
            "redfin.metro_market_tracker": pl.DataFrame(
                [
                    {
                        "period_end": d,
                        "region": "Atlanta, GA metro area",
                        "property_type": "All Residential",
                        "is_seasonally_adjusted": "true",
                        "median_sale_price": 400000.0,
                        "median_sale_price_yoy": 0.02,
                        "median_dom": 30.0,
                        "inventory": 100.0,
                        "months_of_supply": 3.0,
                        "avg_sale_to_list": 0.99,
                    }
                    for d in dates
                ]
            ),
            "zillow.metro_zhvi": pl.DataFrame(
                [
                    {"period_end": d, "regionname": "Atlanta, GA", "regiontype": "msa", "statename": "GA", "zhvi": 300000.0}
                    for d in dates
                ]
            ),
            "zillow.metro_zori": pl.DataFrame(
                [
                    {"period_end": d, "regionname": "Atlanta, GA", "regiontype": "msa", "statename": "GA", "zori": 2000.0}
                    for d in dates
                ]
            ),
            "fred.mortgage_rates": pl.DataFrame(
                [
                    {"date": dt.datetime(2025, 1, 5), "value": 6.0},
                    {"date": dt.datetime(2025, 1, 15), "value": 7.0},
                    {"date": dt.datetime(2025, 2, 5), "value": 7.1},
                    {"date": dt.datetime(2025, 3, 5), "value": 7.2},
                ]
            ),
        }

        result = run_gold_transforms(inputs, _dataset_config())
        self.assertEqual(3, result.height)
        self.assertTrue(result.get_column("month_end").is_unique().all())

    def test_heuristic_score_columns_are_not_present(self) -> None:
        month = dt.datetime(2025, 1, 31)
        next_month = dt.datetime(2025, 2, 28)
        inputs = {
            "redfin.metro_market_tracker": pl.DataFrame(
                [
                    {
                        "period_end": month,
                        "region": "Atlanta, GA metro area",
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
                        "period_end": next_month,
                        "region": "Atlanta, GA metro area",
                        "property_type": "All Residential",
                        "is_seasonally_adjusted": "true",
                        "median_sale_price": 401000.0,
                        "median_sale_price_yoy": 0.02,
                        "median_dom": 31.0,
                        "inventory": 101.0,
                        "months_of_supply": 3.0,
                        "avg_sale_to_list": 0.99,
                    },
                ]
            ),
            "zillow.metro_zhvi": pl.DataFrame(
                [
                    {"period_end": month, "regionname": "Atlanta, GA", "regiontype": "msa", "statename": "GA", "zhvi": 300000.0},
                    {"period_end": next_month, "regionname": "Atlanta, GA", "regiontype": "msa", "statename": "GA", "zhvi": 301000.0},
                ]
            ),
            "zillow.metro_zori": pl.DataFrame(
                [
                    {"period_end": month, "regionname": "Atlanta, GA", "regiontype": "msa", "statename": "GA", "zori": 2000.0},
                    {"period_end": next_month, "regionname": "Atlanta, GA", "regiontype": "msa", "statename": "GA", "zori": 2005.0},
                ]
            ),
            "fred.mortgage_rates": pl.DataFrame(
                [
                    {"date": dt.datetime(2025, 1, 5), "value": 6.0},
                    {"date": dt.datetime(2025, 2, 5), "value": 7.0},
                ]
            ),
        }
        result = run_gold_transforms(inputs, _dataset_config())
        self.assertNotIn("score_inventory_component", result.columns)
        self.assertNotIn("score_supply_component", result.columns)
        self.assertNotIn("score_price_component", result.columns)
        self.assertNotIn("score_dom_component", result.columns)
        self.assertNotIn("score_rate_component", result.columns)
        self.assertNotIn("buyer_favorability_index", result.columns)
        self.assertNotIn("buyer_favorability_label", result.columns)
        self.assertNotIn("buyer_favorability_trend_3m", result.columns)

    def test_supports_zori_nsa_source_key_from_config(self) -> None:
        month = dt.datetime(2025, 1, 31)
        next_month = dt.datetime(2025, 2, 28)
        dataset_config = _dataset_config_with_sources(
            (
                GoldSourceRef("redfin", "metro_market_tracker", ("period_end", "region", "property_type", "is_seasonally_adjusted")),
                GoldSourceRef("zillow", "metro_zhvi", ("period_end", "regionname", "regiontype", "statename", "zhvi")),
                GoldSourceRef("zillow", "metro_zori_nsa", ("period_end", "regionname", "regiontype", "statename", "zori")),
                GoldSourceRef("fred", "mortgage_rates", ("date", "value")),
            )
        )
        inputs = {
            "redfin.metro_market_tracker": pl.DataFrame(
                [
                    {
                        "period_end": month,
                        "region": "Atlanta, GA metro area",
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
                        "period_end": next_month,
                        "region": "Atlanta, GA metro area",
                        "property_type": "All Residential",
                        "is_seasonally_adjusted": "true",
                        "median_sale_price": 401000.0,
                        "median_sale_price_yoy": 0.02,
                        "median_dom": 31.0,
                        "inventory": 101.0,
                        "months_of_supply": 3.0,
                        "avg_sale_to_list": 0.99,
                    },
                ]
            ),
            "zillow.metro_zhvi": pl.DataFrame(
                [
                    {"period_end": month, "regionname": "Atlanta, GA", "regiontype": "msa", "statename": "GA", "zhvi": 300000.0},
                    {"period_end": next_month, "regionname": "Atlanta, GA", "regiontype": "msa", "statename": "GA", "zhvi": 301000.0},
                ]
            ),
            "zillow.metro_zori_nsa": pl.DataFrame(
                [
                    {"period_end": month, "regionname": "Atlanta, GA", "regiontype": "msa", "statename": "GA", "zori": 2000.0},
                    {"period_end": next_month, "regionname": "Atlanta, GA", "regiontype": "msa", "statename": "GA", "zori": 2005.0},
                ]
            ),
            "fred.mortgage_rates": pl.DataFrame(
                [
                    {"date": dt.datetime(2025, 1, 5), "value": 6.0},
                    {"date": dt.datetime(2025, 2, 5), "value": 7.0},
                ]
            ),
        }

        result = run_gold_transforms(inputs, dataset_config)
        self.assertEqual(2, result.height)
        self.assertIn("zori", result.columns)

    def test_raises_on_ambiguous_zori_source_mapping(self) -> None:
        ambiguous_sources = (
            GoldSourceRef("redfin", "metro_market_tracker", ("period_end", "region", "property_type", "is_seasonally_adjusted")),
            GoldSourceRef("zillow", "metro_zhvi", ("period_end", "regionname", "regiontype", "statename", "zhvi")),
            GoldSourceRef("zillow", "metro_zori", ("period_end", "regionname", "regiontype", "statename", "zori")),
            GoldSourceRef("zillow", "metro_zori_nsa", ("period_end", "regionname", "regiontype", "statename", "zori")),
            GoldSourceRef("fred", "mortgage_rates", ("date", "value")),
        )
        dataset_config = _dataset_config_with_sources(ambiguous_sources)

        with self.assertRaisesRegex(
            ValueError,
            "ambiguous source role 'zillow.metro_zori'",
        ):
            run_gold_transforms(inputs={}, dataset_config=dataset_config)

    def test_raises_on_missing_required_source_role_resolution(self) -> None:
        missing_mortgage_sources = (
            GoldSourceRef("redfin", "metro_market_tracker", ("period_end", "region", "property_type", "is_seasonally_adjusted")),
            GoldSourceRef("zillow", "metro_zhvi", ("period_end", "regionname", "regiontype", "statename", "zhvi")),
            GoldSourceRef("zillow", "metro_zori", ("period_end", "regionname", "regiontype", "statename", "zori")),
        )
        dataset_config = _dataset_config_with_sources(missing_mortgage_sources)

        with self.assertRaisesRegex(
            ValueError,
            "missing required source role 'fred.mortgage_rates'",
        ):
            run_gold_transforms(inputs={}, dataset_config=dataset_config)

    def test_nsa_config_fails_when_only_sa_zori_input_is_present(self) -> None:
        month = dt.datetime(2025, 1, 31)
        dataset_config = _dataset_config_nsa()
        inputs = {
            "redfin.metro_market_tracker": pl.DataFrame(
                [
                    {
                        "period_end": month,
                        "region": "Atlanta, GA metro area",
                        "property_type": "All Residential",
                        "is_seasonally_adjusted": "false",
                        "median_sale_price": 400000.0,
                        "median_sale_price_yoy": 0.02,
                        "median_dom": 30.0,
                        "inventory": 100.0,
                        "months_of_supply": 3.0,
                        "avg_sale_to_list": 0.99,
                    }
                ]
            ),
            "zillow.metro_zhvi": pl.DataFrame(
                [
                    {"period_end": month, "regionname": "Atlanta, GA", "regiontype": "msa", "statename": "GA", "zhvi": 300000.0}
                ]
            ),
            "zillow.metro_zori": pl.DataFrame(
                [
                    {"period_end": month, "regionname": "Atlanta, GA", "regiontype": "msa", "statename": "GA", "zori": 2000.0}
                ]
            ),
            "fred.mortgage_rates": pl.DataFrame([{"date": month, "value": 6.0}]),
        }

        with self.assertRaisesRegex(
            ValueError,
            "Missing required input dataframe: zillow.metro_zori_nsa",
        ):
            run_gold_transforms(inputs, dataset_config)

    def test_nsa_redfin_filter_fails_fast_when_only_sa_rows_exist(self) -> None:
        month = dt.datetime(2025, 1, 31)
        dataset_config = _dataset_config_nsa()
        inputs = {
            "redfin.metro_market_tracker": pl.DataFrame(
                [
                    {
                        "period_end": month,
                        "region": "Atlanta, GA metro area",
                        "property_type": "All Residential",
                        "is_seasonally_adjusted": "true",
                        "median_sale_price": 400000.0,
                        "median_sale_price_yoy": 0.02,
                        "median_dom": 30.0,
                        "inventory": 100.0,
                        "months_of_supply": 3.0,
                        "avg_sale_to_list": 0.99,
                    }
                ]
            ),
            "zillow.metro_zhvi": pl.DataFrame(
                [
                    {"period_end": month, "regionname": "Atlanta, GA", "regiontype": "msa", "statename": "GA", "zhvi": 300000.0}
                ]
            ),
            "zillow.metro_zori_nsa": pl.DataFrame(
                [
                    {"period_end": month, "regionname": "Atlanta, GA", "regiontype": "msa", "statename": "GA", "zori": 2000.0}
                ]
            ),
            "fred.mortgage_rates": pl.DataFrame([{"date": month, "value": 6.0}]),
        }

        with self.assertRaisesRegex(
            ValueError,
            "Redfin Atlanta filter returned zero rows for metro_market_tracker.",
        ):
            run_gold_transforms(inputs, dataset_config)


if __name__ == "__main__":
    unittest.main()
