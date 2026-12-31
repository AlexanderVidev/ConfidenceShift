import unittest

import numpy as np

from comparison import baseline_check, paired_intervals, workload
from metrics import evaluate_probabilities
from splits import load_splits, CAL
from config import SEED


class ComparisonTests(unittest.TestCase):
    def test_cutoff_and_tie_order(self):
        ids = np.array([4, 1, 2, 3, 5])
        labels = np.array([1, 0, 1, 1, 0])
        probs = np.array([[.05, .95]] * 5)
        row, curve = workload(ids, labels, probs)
        self.assertEqual(row["at95_accepted"], 5)
        self.assertEqual(row["top80_accepted"], 4)
        self.assertEqual(row["top80_mistakes"], 1)
        self.assertEqual(curve.risk.iloc[0], 1)
        row, _ = workload(ids, labels, np.full((5, 2), .5))
        self.assertIsNone(row["at95_risk"])

    def test_intervals_against_reference(self):
        labels = np.array([0, 1, 0, 1, 1])
        raw = np.array([[.9, .1], [.1, .9], [.4, .6], [.5, .5], [0., 1.]])
        calibrated = raw * .8 + .1
        result = paired_intervals(labels, {"raw": raw, "scaled": calibrated}, samples=70)
        rng = np.random.default_rng(SEED)
        diffs = []
        for idx in rng.integers(5, size=(70, 5)):
            a = evaluate_probabilities(labels[idx], raw[idx])
            b = evaluate_probabilities(labels[idx], calibrated[idx])
            diffs.append({k: b[k]-a[k] for k in result["scaled"]})
        for k, bounds in result["scaled"].items():
            np.testing.assert_allclose(bounds, np.quantile([d[k] for d in diffs], [.025, .975]),
                                       atol=1e-12)

    def test_label_change_blocks_comparison(self):
        frames = load_splits()
        baseline_check(frames)
        frames[CAL].loc[0, ["logit_0", "logit_1"]] = [-1., 1.]
        with self.assertRaisesRegex(ValueError, "changed IDs"):
            baseline_check(frames)
