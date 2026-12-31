import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from benchmark import protocol, run
from prediction import predict, validate_manifest
from splits import CAL, PROTOCOL, SPLITS, load_splits, validate


class BenchmarkTests(unittest.TestCase):
    def test_cached_run(self):
        with TemporaryDirectory() as root:
            directory = run("distilbert", root=Path(root))
            manifest = json.loads((directory / "manifest.json").read_text())
            validate_manifest(manifest, "distilbert")
            rows = json.loads((directory / "metrics.json").read_text())
            self.assertEqual(len(rows), 6)
            self.assertEqual({row["run_id"] for row in rows}, {directory.name})
            self.assertAlmostEqual(rows[4]["ece"], .035519, places=5)
            with self.assertRaises(ValueError):
                run("bert", root=Path(root))

    def test_alignment(self):
        frames = load_splits()
        df = frames[CAL]
        for bad in (df.iloc[1:], df.assign(label=1-df.label), df.assign(example_id=1),
                    df.assign(partition="evaluation"), df.iloc[::-1]):
            with self.assertRaises(ValueError):
                validate({**frames, CAL: bad}, fresh=False)

    def test_text_leakage(self):
        frames = load_splits()
        for name in SPLITS:
            frames[name]["text"] = name
        frames[SPLITS[-1]].loc[0, "text"] = " SST2_CALIBRATION "
        with self.assertRaisesRegex(ValueError, "leakage"):
            validate(frames, fresh=True)

    def setUp(self):
        self.manifest = dict(protocol("distilbert"), run_id="synthetic",
                             parameters=dict(temperature=2, slope=1, intercept=-1))

    @patch("prediction._infer", return_value=(np.zeros((1, 2)), False))
    def test_contract(self, infer):
        fixture = json.loads((PROTOCOL / "prediction.json").read_text())
        response = predict(**fixture["request"], manifest=self.manifest)
        self.assertEqual(response, fixture["response"])
        self.assertFalse(response["results"]["raw"]["review"])
        invalid = json.loads((PROTOCOL / "invalid.json").read_text())
        with self.assertRaisesRegex(ValueError, invalid["response"]["error"]):
            predict(**invalid["request"], manifest=self.manifest)
        infer.assert_called_once()

    def test_reject_invalid_requests_and_artifacts(self):
        for model, threshold in [("bert", .8), ("unknown", .8), ("distilbert", True),
                                 ("distilbert", .49), ("distilbert", float("nan"))]:
            with self.assertRaises(ValueError):
                predict("test", model, threshold, manifest=self.manifest)
        for key in ("schema_version", "checkpoint", "split_sha256", "parameters"):
            with self.assertRaises(ValueError):
                validate_manifest({**self.manifest, key: None}, "distilbert")
