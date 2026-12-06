import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest
from besslab.core import Battery
from besslab.experiment import run_experiment

ROOT = Path(__file__).resolve().parents[1]


class ExperimentTests(unittest.TestCase):
    def test_default_recomputes_published_day(self):
        log, metrics = run_experiment("2025-11-01")
        reference = pd.read_csv(ROOT/"artifacts/real/daily_metrics.csv")
        reference = reference[reference.date == "2025-11-01"].set_index("strategy").sort_index()
        actual = metrics.set_index("strategy").sort_index()
        self.assertEqual(len(log), 48*11)
        self.assertEqual(list(actual.index), list(reference.index))
        np.testing.assert_allclose(actual.net_aud, reference.net_aud, atol=1e-5)

    def test_changed_battery_obeys_limits_and_labels_transfer(self):
        battery = Battery(capacity_mwh=60, power_mw=8, eta_charge=0.9, eta_discharge=0.9)
        log, metrics = run_experiment("2025-12-31", battery=battery)
        self.assertTrue(log.soc.between(0.2-1e-8, 0.8+1e-8).all())
        self.assertLessEqual(log.grid_mw.abs().max(), 8+1e-7)
        np.testing.assert_allclose(log.groupby("strategy").tail(1).energy_mwh, 30, atol=1e-7)
        np.testing.assert_allclose(log.revenue_aud, -log.grid_mw*0.5*log.price_aud_mwh, atol=1e-6)
        self.assertTrue(metrics[metrics.strategy.str.contains("DQN")].strategy.str.contains("battery transfer").all())

    def test_rejects_training_dates_and_incomplete_window(self):
        for start, days in [("2025-10-31", 1), ("2025-12-31", 2), ("2025-11-01", 8),
                            ("2025-11-01 00:30", 1), ("2025-11-01", 1.5)]:
            with self.subTest(start=start, days=days), self.assertRaises(ValueError):
                run_experiment(start, days)

    def test_ui_runs_and_keeps_submitted_settings(self):
        app = AppTest.from_file(str(ROOT/"app.py"), default_timeout=60).run()
        next(r for r in app.radio if r.label == "Real-data mode").set_value("Run an interactive experiment").run()
        self.assertFalse(app.exception)
        next(n for n in app.number_input if n.label == "Experiment capacity (MWh)").set_value(60.0)
        next(b for b in app.button if "Run experiment" in b.label).click().run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.dataframe[0].value), 11)
        self.assertTrue(any("transfer" in w.value for w in app.warning))
        self.assertTrue(any("60 MWh" in c.value for c in app.caption))
        next(n for n in app.number_input if n.label == "Experiment capacity (MWh)").set_value(80.0).run()
        self.assertTrue(any("60 MWh" in c.value for c in app.caption))
        self.assertFalse(any("80 MWh" in c.value for c in app.caption))
