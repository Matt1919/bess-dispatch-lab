import unittest
from pathlib import Path
from streamlit.testing.v1 import AppTest


class AppTests(unittest.TestCase):
    def test_real_data_default_and_day_selection(self):
        root = Path(__file__).resolve().parents[1]
        if not (root/"artifacts"/"real"/"manifest.json").exists():
            self.skipTest("Real results not bundled")
        app = AppTest.from_file(str(root/"app.py"), default_timeout=45).run()
        self.assertEqual(len(app.exception), 0)
        self.assertEqual(len(app.metric), 4)
        strategy = next(s for s in app.selectbox if s.label == "Inspect real-data strategy")
        self.assertEqual(len(strategy.options), 11)
        next(s for s in app.selectbox if s.label == "Real-data test window").set_value("2025-11-02").run()
        self.assertEqual(len(app.exception), 0)
        import pandas as pd
        daily = pd.read_csv(root/"artifacts"/"real"/"daily_metrics.csv")
        value = daily[(daily.date == "2025-11-02") & (daily.strategy == "Ridge forecast MPC")].net_aud.iloc[0]
        self.assertEqual(app.metric[0].value, f"AUD {value:,.0f}")

    def test_default_and_parameter_change(self):
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1]/"app.py"), default_timeout=45).run()
        app.sidebar.radio[0].set_value("Built-in synthetic example").run()
        self.assertEqual(len(app.exception), 0)
        self.assertEqual(len(app.metric), 4)
        app.sidebar.selectbox[0].select("2025-02-05").run()
        self.assertEqual(len(app.exception), 0)
        app.sidebar.number_input[0].set_value(60.0).run()
        self.assertEqual(len(app.exception), 0)
        self.assertFalse(any(s.startswith("DQN") for s in app.selectbox[0].options))
        app.sidebar.radio[0].set_value("Upload your CSV").run()
        self.assertEqual(len(app.exception), 0)
        self.assertTrue(any("Upload a price CSV" in x.value for x in app.info))


if __name__ == "__main__":
    unittest.main()
