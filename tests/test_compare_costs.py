"""Settlement sign, energy units, asymmetric prices, and complete joins."""

import tempfile
import json
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.evaluation.compare_costs import cashflows, compare_costs


class PriceComparisonTests(unittest.TestCase):
    def test_four_payment_directions_and_no_power_conversion(self):
        result = cashflows([10, 10, 10, 10], [8, 12, 8, 12], 50,
                           [100, 100, -100, -100], [100, 100, -100, -100])
        np.testing.assert_array_equal(result["settlement_eur"], [200, -200, -200, 200])
        np.testing.assert_array_equal(result["total_cost_eur"], [600, 400, 200, 800])
        np.testing.assert_array_equal(result["additional_procurement_cost_eur"], [100, -100, -300, 300])
        np.testing.assert_array_equal(result["settlement_charges_eur"], [200, 0, 0, 200])
        np.testing.assert_array_equal(result["settlement_credits_eur"], [0, 200, 200, 0])

    def test_directional_prices_and_negative_day_ahead(self):
        result = cashflows([10, 10], [8, 12], -50, 100, -30)
        np.testing.assert_array_equal(result["settlement_eur"], [200, 60])
        np.testing.assert_array_equal(result["total_cost_eur"], [-200, -540])
        np.testing.assert_array_equal(result["additional_procurement_cost_eur"], [300, -40])

    def test_equal_prices_make_forecast_errors_cost_neutral(self):
        for price in (-30, 80):
            result = cashflows([10, 10, 10], [8, 10, 12], price, price, price)
            np.testing.assert_array_equal(result["total_cost_eur"], np.full(3, 10 * price))
            np.testing.assert_array_equal(result["additional_procurement_cost_eur"], [0, 0, 0])

    def test_nonfinite_inputs_rejected(self):
        with self.assertRaisesRegex(ValueError, "non-finite"):
            cashflows(10, 8, 50, np.nan, 100)

    def test_apc_identity_and_perfect_forecast(self):
        actual = np.array([10, 10, 10, 10, -5, 10])
        forecast = np.array([8, 12, 8, 12, -3, 10])
        day_ahead = np.array([50, 50, -30, -30, 20, 50])
        rebap = np.array([100, 100, -100, -100, 60, 100])
        result = cashflows(actual, forecast, day_ahead, rebap, rebap)
        np.testing.assert_array_equal(result["additional_procurement_cost_eur"],
                                      (actual - forecast) * (rebap - day_ahead))
        np.testing.assert_array_equal(result["additional_procurement_cost_eur"],
                                      result["total_cost_eur"] - result["perfect_forecast_cost_eur"])
        self.assertEqual(result["additional_procurement_cost_eur"][-1], 0)

    def test_exported_comparison_uses_apc_with_negative_or_zero_benchmark(self):
        with tempfile.TemporaryDirectory() as temp:
            run = Path(temp)
            (run / "predictions").mkdir()
            dates = pd.date_range("2025-01-01", periods=2, freq="h", tz="UTC")
            pd.DataFrame({"target_timestamp": dates, "horizon_step": 96, "actual": 10,
                          "chronos2_prediction": 9, "gbt_prediction": 8,
                          "transnetbw_prediction": 12}).to_csv(
                run / "predictions/evaluation_overview_step96.csv", index=False)
            source = run / "prices.csv"
            source.write_text("synthetic price fixture", encoding="utf-8")
            day_ahead = pd.DataFrame({"target_timestamp": dates, "day_ahead_eur_per_mwh": 50})
            for rebap in (100, 50):
                settlement = pd.DataFrame({"target_timestamp": dates,
                    "rebap_short_eur_per_mwh": rebap, "rebap_long_eur_per_mwh": rebap})
                with self.subTest(rebap=rebap), \
                     patch("src.evaluation.compare_costs.load_day_ahead", return_value=day_ahead), \
                     patch("src.evaluation.compare_costs.load_settlement", return_value=settlement):
                    summary = compare_costs(run, source, source)
                    self.assertEqual(summary["comparison_metric"], "additional_procurement_cost_eur")
                    expected = {"Chronos-2": 2 * (rebap - 50), "GBT": 4 * (rebap - 50),
                                "TransnetBW": -4 * (rebap - 50)}
                    daily = pd.read_csv(run / "metrics/price_comparison_step96_daily.csv")
                    for model, apc in expected.items():
                        self.assertEqual(summary["metrics"][model]["additional_procurement_cost_eur"], apc)
                        self.assertEqual(summary["metrics"][model]["apc_reduction_vs_transnetbw_eur"],
                                         expected["TransnetBW"] - apc)
                        self.assertEqual(daily.loc[daily.model.eq(model), "additional_procurement_cost_eur"].sum(), apc)
                        self.assertNotIn("total_cost_eur", summary["metrics"][model])
                    self.assertEqual(json.loads((run / "metrics/price_comparison_step96.json").read_text()), summary)

    def test_missing_prices_and_duplicate_deliveries_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            run = Path(temp)
            (run / "predictions").mkdir()
            rows = pd.DataFrame({"target_timestamp": ["2025-01-01T00:00Z", "2025-01-01T01:00Z"],
                                 "horizon_step": 96, "actual": 10,
                                 "gbt_prediction": 8, "chronos2_prediction": 9, "transnetbw_prediction": 12})
            path = run / "predictions/evaluation_overview_step96.csv"
            rows.to_csv(path, index=False)
            dates = pd.to_datetime(rows.target_timestamp, utc=True)
            prices = pd.DataFrame({"target_timestamp": dates.iloc[:1], "day_ahead_eur_per_mwh": 50})
            settlement = pd.DataFrame({"target_timestamp": dates, "rebap_short_eur_per_mwh": 100, "rebap_long_eur_per_mwh": 100})
            with patch("src.evaluation.compare_costs.load_day_ahead", return_value=prices), \
                 patch("src.evaluation.compare_costs.load_settlement", return_value=settlement):
                with self.assertRaisesRegex(ValueError, "no rows are silently excluded"):
                    compare_costs(run, "unused", "unused")
            pd.concat([rows, rows.iloc[:1]]).to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "exactly one forecast"):
                compare_costs(run, "unused", "unused")


if __name__ == "__main__":
    unittest.main()
