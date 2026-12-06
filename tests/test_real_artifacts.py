import json
from pathlib import Path
import unittest
import numpy as np
import pandas as pd
from besslab.benchmark import digest
from besslab.core import Battery, simulate
from besslab.forecast import predict
from besslab.policies import NeuralPolicy
from besslab.real_market import prepare

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"artifacts"/"real"


@unittest.skipUnless((OUT/"manifest.json").exists(), "Real-market artifacts not installed")
class RealArtifactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frame, cls.train, cls.validation, cls.test = prepare(pd.read_csv(ROOT/"data"/"aemo"/"NSW1_2025_30min.csv"))
        cls.log = pd.read_csv(OUT/"dispatch.csv.gz", parse_dates=["timestamp"])
        cls.metrics = pd.read_csv(OUT/"metrics.csv").set_index("strategy")

    def test_saved_all_policy_logs_obey_physics_and_settlement(self):
        log, b = self.log, Battery()
        self.assertEqual(log.strategy.nunique(), 11)
        self.assertTrue(log.groupby("strategy").size().eq(61*48).all())
        delta = np.where(log.grid_mw >= 0, log.grid_mw*b.dt_hours*b.eta_charge,
                         log.grid_mw*b.dt_hours/b.eta_discharge)
        np.testing.assert_allclose(log.energy_mwh-log.energy_before_mwh, delta, atol=1e-7)
        np.testing.assert_allclose(log.revenue_aud, -log.grid_mw*0.5*log.price_aud_mwh, atol=1e-6)
        self.assertTrue(log.soc.between(0.2-1e-8, 0.8+1e-8).all())
        self.assertLessEqual(log.grid_mw.abs().max(), 10+1e-7)
        ends = log.groupby(["strategy", log.timestamp.dt.date]).tail(1)
        np.testing.assert_allclose(ends.energy_mwh, 20, atol=1e-7)
        np.testing.assert_allclose(log.groupby("strategy").net_aud.sum().sort_index(),
                                   self.metrics.net_aud.sort_index(), atol=1e-5)

    def test_dqn_artifacts_replay_on_true_prices_with_lagged_information(self):
        for seed in (7, 19, 42):
            model = json.loads((OUT/f"dqn_seed_{seed}.json").read_text())
            self.assertEqual(model["train_sha256"], digest(self.train))
            self.assertEqual(model["signal_column"], "observed_price")
            log = simulate(self.test, NeuralPolicy(model), decision_prices=self.test.observed_price.to_numpy())
            self.assertAlmostEqual(log.net_aud.sum(), self.metrics.loc[f"Real DQN seed {seed}", "net_aud"], places=4)

    def test_saved_forecast_is_causal_and_matches_trace(self):
        model = json.loads((OUT/"forecast_model.json").read_text())
        origin = int(self.test.index[0])
        prices = self.frame.price_aud_mwh.to_numpy(copy=True)
        times = self.frame.timestamp.to_numpy()
        forecast = predict(model, prices, times, origin)
        prices[origin:] = 999999
        np.testing.assert_array_equal(forecast, predict(model, prices, times, origin))
        trace = pd.read_csv(OUT/"forecast_trace.csv")
        self.assertAlmostEqual(forecast[0], trace.ridge_next_price.iloc[0], places=7)
        self.assertLess(model["max_training_label_index"], model["validation_stop_index"])


if __name__ == "__main__":
    unittest.main()
