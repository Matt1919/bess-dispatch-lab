import unittest
import numpy as np
from besslab.core import Battery, transition, simulate, synthetic_prices, split_prices, validate_prices
from besslab.policies import oracle_log, threshold_policy


class PhysicsTests(unittest.TestCase):
    def test_charge_discharge_losses_and_grid_power(self):
        b = Battery()
        e1, p1 = transition(20, 10, 47, b)
        self.assertAlmostEqual(e1, 24.75)
        e2, p2 = transition(e1, -10, 46, b)
        self.assertLess(e2, 20)
        self.assertAlmostEqual(e2, 24.75-5/0.95)
        self.assertEqual(p1, 10)
        self.assertAlmostEqual(p2, -10)

    def test_random_policy_energy_balance_bounds_and_daily_closure(self):
        rng, b = np.random.default_rng(9), Battery()
        log = simulate(synthetic_prices(4), lambda *args: rng.uniform(-30, 30), b)
        self.assertTrue(log.soc.between(0.2-1e-9, 0.8+1e-9).all())
        self.assertLessEqual(log.grid_mw.abs().max(), 10+1e-9)
        delta = np.where(log.grid_mw >= 0, log.grid_mw*0.5*0.95, log.grid_mw*0.5/0.95)
        np.testing.assert_allclose(log.energy_mwh-log.energy_before_mwh, delta, atol=1e-9)
        np.testing.assert_allclose(log.groupby(log.timestamp.dt.date).tail(1).energy_mwh, 20, atol=1e-9)
        np.testing.assert_allclose(log.net_aud, -log.grid_mw*0.5*log.price_aud_mwh-log.grid_mw.abs()*0.5*1.1)

    def test_oracle_dominates_feasible_rule_and_idle(self):
        train, _, test = split_prices(synthetic_prices(12))
        oracle = oracle_log(test)
        rule = simulate(test, threshold_policy(train))
        self.assertGreaterEqual(oracle.net_aud.sum()+1e-5, rule.net_aud.sum())
        self.assertGreaterEqual(oracle.net_aud.sum(), -1e-5)

    def test_flat_positive_price_cannot_generate_arbitrage_profit(self):
        frame = synthetic_prices(1)
        frame["price_aud_mwh"] = 100
        self.assertAlmostEqual(oracle_log(frame).net_aud.sum(), 0, places=5)

    def test_negative_price_oracle_still_obeys_physics(self):
        frame = synthetic_prices(1)
        frame["price_aud_mwh"] = -100
        log = oracle_log(frame)
        delta = np.where(log.grid_mw >= 0, log.grid_mw*0.5*0.95, log.grid_mw*0.5/0.95)
        np.testing.assert_allclose(log.energy_mwh-log.energy_before_mwh, delta, atol=1e-7)
        self.assertAlmostEqual(log.energy_mwh.iloc[-1], 20, places=6)

    def test_bad_csvs_fail_explicitly(self):
        good = synthetic_prices(2)
        for bad in [good.drop(index=8), good.iloc[::-1], good.iloc[:-1],
                    good.assign(price_aud_mwh=np.nan), good.assign(timestamp="invalid")]:
            with self.assertRaises((ValueError, TypeError)):
                validate_prices(bad)
        with self.assertRaises(ValueError):
            Battery(eta_charge=1.1)

    def test_temporal_splits_and_future_mutations(self):
        data = synthetic_prices()
        train, val, test = split_prices(data)
        self.assertLess(train.timestamp.max(), val.timestamp.min())
        self.assertLess(val.timestamp.max(), test.timestamp.min())
        original = threshold_policy(train)
        data.loc[data.timestamp >= test.timestamp.min(), "price_aud_mwh"] = 1e6
        changed_train, _, _ = split_prices(data)
        changed = threshold_policy(changed_train)
        for price in [-100, 0, 50, 100, 1000]:
            self.assertEqual(original(20, price, 0, 48), changed(20, price, 0, 48))


if __name__ == "__main__":
    unittest.main()
