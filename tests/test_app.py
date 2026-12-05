import unittest
from pathlib import Path
from streamlit.testing.v1 import AppTest


class AppTests(unittest.TestCase):
    def test_default_and_parameter_change(self):
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1]/"app.py"), default_timeout=45).run()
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
