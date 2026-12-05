from dataclasses import replace
import json
from pathlib import Path
import unittest
import numpy as np
import pandas as pd
from besslab.benchmark import evaluate, digest
from besslab.core import Battery, split_prices, synthetic_prices

ROOT = Path(__file__).resolve().parents[1]


class ArtifactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train, cls.validation, cls.test = split_prices(synthetic_prices())
        cls.models = [json.loads(p.read_text(encoding="utf-8"))
                      for p in sorted((ROOT/"artifacts").glob("dqn_seed_*.json"))]

    def test_bundled_replay_matches_recorded_metrics(self):
        if not self.models:
            self.skipTest("Training artifacts are optional")
        _, metrics = evaluate(self.train, self.test, models=self.models)
        recorded = pd.read_csv(ROOT/"artifacts"/"metrics.csv")
        self.assertEqual(metrics.strategy.tolist(), recorded.strategy.tolist())
        np.testing.assert_allclose(metrics.net_aud, recorded.net_aud, atol=1e-4)
        self.assertLess(metrics.max_terminal_error_mwh.max(), 1e-6)

    def test_model_is_bound_to_training_data_and_battery(self):
        if not self.models:
            self.skipTest("Training artifacts are optional")
        modified = self.train.copy()
        modified.loc[0, "price_aud_mwh"] += 1
        with self.assertRaises(ValueError):
            evaluate(modified, self.test, models=self.models, include_oracle=False)
        with self.assertRaises(ValueError):
            evaluate(self.train, self.test, battery=replace(Battery(), capacity_mwh=60),
                     models=self.models, include_oracle=False)

    def test_checkpoints_were_selected_on_validation(self):
        if not self.models:
            self.skipTest("Training artifacts are optional")
        self.assertEqual({m["seed"] for m in self.models}, {7, 19, 42})
        for m in self.models:
            self.assertEqual(m["train_sha256"], digest(self.train))
            self.assertEqual(m["validation_sha256"], digest(self.validation))
            self.assertAlmostEqual(m["validation_net_aud"], max(h["validation_net_aud"] for h in m["history"]))

    def test_csv_round_trip_preserves_data_identity(self):
        import io
        restored, _, _ = split_prices(pd.read_csv(io.StringIO(synthetic_prices().to_csv(index=False))))
        self.assertEqual(digest(self.train), digest(restored))


if __name__ == "__main__":
    unittest.main()
