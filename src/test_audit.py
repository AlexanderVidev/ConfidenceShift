import unittest

from audit import audit, load
from config import RESULTS_DIR


class AuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train = load(RESULTS_DIR / "sst2_calibration_logits.csv")
        cls.test = load(RESULTS_DIR / "sst2_evaluation_logits.csv")

    def test_split(self):
        self.assertEqual(len(self.train), 436)
        self.assertEqual(len(self.test), 436)
        self.assertFalse(set(self.train.example_id) & set(self.test.example_id))

    def test_overlap(self):
        with self.assertRaisesRegex(ValueError, "Overlapping"):
            audit(self.train, self.train, .9)

    def test_no_accepted_examples(self):
        self.assertIsNone(audit(self.train, self.test, 1)["raw"]["accepted_accuracy"])

    def test_imdb(self):
        imdb = load(RESULTS_DIR / "imdb_evaluation_logits.csv")
        report = audit(self.train, imdb, .95)
        self.assertEqual(len(imdb), 2000)
        for method, expected in [("raw", .088898), ("temperature", .035519), ("platt", .025548)]:
            self.assertAlmostEqual(report[method]["ece"], expected, places=5)
        self.assertEqual(report["temperature"]["accuracy"], .8915)
        self.assertEqual(report["temperature"]["review_count"], 1439)

    def test_bad_threshold(self):
        with self.assertRaises(ValueError):
            audit(self.train, self.test, .4)
