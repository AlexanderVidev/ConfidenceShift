"""Recompute the release from frozen logits in a temporary directory."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from artifacts import ROOT, scores_for
from comparison import write_report
from registry import MODELS


def verify():
    with TemporaryDirectory() as work:
        expected = ROOT / "report"
        replay = Path(work) / "report"
        write_report(((m, *scores_for(m)) for m in MODELS), replay)
        for name, count in [("comparison", 18), ("intervals", 48), ("risk_coverage", 21924)]:
            actual = pd.read_csv(replay / f"{name}.csv")
            if len(actual) != count:
                raise ValueError(f"Unexpected number of {name} rows")
            pd.testing.assert_frame_equal(actual, pd.read_csv(expected / f"{name}.csv"),
                                          rtol=1e-7, atol=1e-9)
            print(f"Verified {count} {name} rows")
        baseline = json.loads((expected / "baseline.json").read_text())
        for split, values in json.loads((replay / "baseline.json").read_text()).items():
            for metric, value in values.items():
                np.testing.assert_allclose(baseline[split][metric], value, atol=1e-12)
        if (replay / "summary.md").read_text() != (expected / "summary.md").read_text():
            raise ValueError("Summary differs from scores")


if __name__ == "__main__":
    verify()
