import io
import unittest
import numpy as np
import pandas as pd
from besslab.aemo import aggregate_month
from besslab.core import Battery, synthetic_prices, simulate
from besslab.forecast import features, fit_ridge, predict, seasonal
from besslab.real_market import prepare, rolling_log


class RealMarketTests(unittest.TestCase):
    def test_aemo_interval_ends_month_boundary_and_settlement_equivalence(self):
        timestamps = pd.date_range("2025-02-01 00:05", "2025-03-01", freq="5min")
        raw_prices = np.arange(len(timestamps), dtype=float)-100
        raw = pd.DataFrame(dict(REGION="NSW1", SETTLEMENTDATE=timestamps, RRP=raw_prices, PERIODTYPE="TRADE"))
        blocks = aggregate_month(raw.to_csv(index=False).encode(), "NSW1", 2025, 2)
        self.assertEqual(blocks.timestamp.iloc[0], pd.Timestamp("2025-02-01"))
        self.assertEqual(blocks.timestamp.iloc[-1], pd.Timestamp("2025-02-28 23:30"))
        self.assertEqual(len(blocks), 28*48)
        self.assertAlmostEqual(float((-10*raw_prices/12).sum()), float((-10*blocks.price_aud_mwh*0.5).sum()), places=6)
        with self.assertRaises(ValueError):
            aggregate_month(raw.drop(index=17).to_csv(index=False).encode(), "NSW1", 2025, 2)
        with self.assertRaises(ValueError):
            aggregate_month(raw.to_csv(index=False).encode(), "SA1", 2025, 2)

    def test_forecast_inputs_exclude_current_and_future_prices(self):
        frame = synthetic_prices(30)
        prices, timestamps = frame.price_aud_mwh.to_numpy(), frame.timestamp.to_numpy()
        model = fit_ridge(prices, timestamps, 800, 10)
        changed = prices.copy()
        changed[900:] = 1e7
        np.testing.assert_array_equal(features(prices, timestamps, 900), features(changed, timestamps, 900))
        np.testing.assert_array_equal(predict(model, prices, timestamps, 900), predict(model, changed, timestamps, 900))
        np.testing.assert_array_equal(seasonal(prices, 900), seasonal(changed, 900))
        changed[800:] = -1e7
        refit = fit_ridge(changed, timestamps, 800, 10)
        np.testing.assert_array_equal(model["weights"], refit["weights"])

    def test_real_split_and_lag_alignment(self):
        frame = synthetic_prices(365)
        full, train, validation, test = prepare(frame)
        self.assertEqual(len(test), 61*48)
        self.assertLess(train.timestamp.max(), validation.timestamp.min())
        self.assertLess(validation.timestamp.max(), test.timestamp.min())
        self.assertEqual(test.observed_price.iloc[0], validation.price_aud_mwh.iloc[-1])
        self.assertEqual(full.observed_price.iloc[1], full.price_aud_mwh.iloc[0])

    def test_mpc_decisions_do_not_observe_realized_prices(self):
        day = synthetic_prices(1)
        day["observed_price"] = 0.0
        forecast = np.tile(np.linspace(-20, 150, 48), (48, 1))
        first = rolling_log(day, forecast)
        changed = day.copy()
        changed["price_aud_mwh"] += 10000
        second = rolling_log(changed, forecast)
        np.testing.assert_allclose(first.grid_mw, second.grid_mw, atol=1e-8)
        self.assertAlmostEqual(first.energy_mwh.iloc[-1], Battery().initial_energy)

    def test_lagged_signal_reaches_policy_without_reward_leakage(self):
        day = synthetic_prices(1)
        seen = []
        def act(energy, price, step, steps):
            seen.append(price)
            return 10 if step < 24 else -10
        log = simulate(day, act, decision_prices=np.full(48, -999.0))
        self.assertEqual(seen, [-999.0]*48)
        np.testing.assert_allclose(log.revenue_aud, -log.grid_mw*0.5*day.price_aud_mwh)


if __name__ == "__main__":
    unittest.main()
