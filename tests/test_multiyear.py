import json
from pathlib import Path
import unittest
import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest
from besslab.benchmark import digest
from besslab.core import simulate, Battery
from besslab.multiyear import OUT, YEARS, year_path, split_fold, risk_stats
from besslab.policies import NeuralPolicy


class MultiYearTests(unittest.TestCase):
    def test_leap_year_split_and_training_identity(self):
        frame = pd.DataFrame({"timestamp": pd.date_range("2023-01-01", "2024-12-31 23:30", freq="30min"),
                              "price_aud_mwh": 20.0})
        full, train, validation, test = split_fold(frame, 2024)
        self.assertEqual(len(test), 366*48)
        self.assertLess(train.timestamp.max(), validation.timestamp.min())
        self.assertLess(validation.timestamp.max(), test.timestamp.min())
        self.assertEqual(test.observed_price.iloc[0], validation.price_aud_mwh.iloc[-1])
        changed = frame.copy()
        changed.loc[changed.timestamp >= "2024-01-01", "price_aud_mwh"] = 999999
        _, train2, val2, _ = split_fold(changed, 2024)
        self.assertEqual(digest(train), digest(train2))
        self.assertEqual(digest(validation), digest(val2))

    def test_risk_drawdown_includes_initial_zero(self):
        daily = pd.DataFrame(dict(strategy=["x"]*3, date=["2023-01-01", "2023-01-02", "2023-01-03"],
                                  net_aud=[-10, 30, -50], throughput_mwh=0, efc=0))
        row = risk_stats(daily).iloc[0]
        self.assertEqual(row.max_drawdown_aud, 50)
        self.assertEqual(row.worst_month_aud, -30)
        self.assertEqual(row.top5_positive_day_share, 1)

    @unittest.skipUnless(all((OUT/str(y)/"manifest.json").exists() for y in YEARS), "Multi-year results not installed")
    def test_bundled_years_accounting_and_policy_replay(self):
        for year in YEARS:
            with self.subTest(year=year):
                folder = OUT/str(year)
                frame = pd.concat([pd.read_csv(year_path(y)) for y in (year-1, year)], ignore_index=True)
                frame, train, val, test = split_fold(frame, year)
                manifest = json.loads((folder/"manifest.json").read_text())
                self.assertEqual(digest(test), manifest["test_sha256"])
                self.assertEqual(digest(train), manifest["train_sha256"])
                self.assertEqual(digest(val), manifest["validation_sha256"])
                forecaster = json.loads((folder/"forecast_model.json").read_text())
                self.assertLess(forecaster["max_training_label_index"], int(val.index[0]))
                self.assertEqual(forecaster["validation_stop_index"], int(test.index[0]))
                log = pd.read_csv(folder/"dispatch.csv.gz", parse_dates=["timestamp"])
                self.assertEqual(len(log), len(test)*11)
                self.assertTrue(log.groupby("strategy").size().eq(len(test)).all())
                self.assertTrue(log.soc.between(0.2-1e-8, 0.8+1e-8).all())
                self.assertLessEqual(log.grid_mw.abs().max(), 10+1e-7)
                causal = log[log.strategy != "Perfect foresight (upper bound)"]
                expected = causal.timestamp.map(test.set_index("timestamp").observed_price)
                np.testing.assert_allclose(causal.decision_price_aud_mwh, expected, atol=1e-8)
                np.testing.assert_allclose(log.revenue_aud, -log.grid_mw*0.5*log.price_aud_mwh, atol=1e-6)
                delta = np.where(log.grid_mw >= 0, log.grid_mw*0.5*0.95, log.grid_mw*0.5/0.95)
                np.testing.assert_allclose(log.energy_mwh-log.energy_before_mwh, delta, atol=1e-7)
                np.testing.assert_allclose(log.groupby(["strategy", log.timestamp.dt.date]).tail(1).energy_mwh, 20, atol=1e-7)
                annual = pd.read_csv(folder/"annual.csv").set_index("strategy").sort_index()
                np.testing.assert_allclose(annual.net_aud, log.groupby("strategy").net_aud.sum().sort_index(), atol=1e-5)
                for seed in (7, 19, 42):
                    model = json.loads((folder/f"dqn_seed_{seed}.json").read_text())
                    self.assertEqual(model["train_sha256"], digest(train))
                    day = test.iloc[:48]
                    replay = simulate(day, NeuralPolicy(model), decision_prices=day.observed_price.to_numpy())
                    saved = log[(log.strategy == f"Walk-forward DQN seed {seed}") & (log.timestamp < day.timestamp.iloc[0]+pd.Timedelta(days=1))]
                    np.testing.assert_allclose(replay.grid_mw, saved.grid_mw, atol=1e-7)

    @unittest.skipUnless(all((OUT/str(y)/"manifest.json").exists() for y in YEARS), "Multi-year results not installed")
    def test_cost_ui_recalculates_and_all_years_render(self):
        root = Path(__file__).resolve().parents[1]
        app = AppTest.from_file(str(root/"app.py"), default_timeout=60).run()
        next(r for r in app.radio if r.label == "Real-data mode").set_value("Multi-year validation & costs").run()
        self.assertFalse(app.exception)
        self.assertEqual(app.metric[0].value, "AUD 16,920,000")
        next(n for n in app.number_input if n.label == "Battery pack (AUD/kWh)").set_value(300.0)
        next(b for b in app.button if "Recalculate costs" in b.label).click().run()
        self.assertFalse(app.exception)
        self.assertEqual(app.metric[0].value, "AUD 17,960,000")
