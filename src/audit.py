"""Compare calibration and review workload for any binary classifier."""
import argparse
import json

import numpy as np
import pandas as pd

from calibration import (fit_platt, fit_temperature, get_labels, get_logits,
                         platt_probabilities, temperature_probabilities)
from metrics import evaluate_probabilities


def load(path):
    frame = pd.read_csv(path, dtype={"example_id": str})
    if frame.empty or not frame.label.isin([0, 1]).all():
        raise ValueError("Expected nonempty binary labels")
    if "dataset" in frame:
        frame["example_id"] = frame.dataset.astype("string") + ":" + frame.example_id
    if frame.example_id.isna().any() or not frame.example_id.is_unique:
        raise ValueError("Expected unique example IDs")
    if not np.isfinite(get_logits(frame)).all():
        raise ValueError("Logits must be finite")
    return frame


def audit(train, test, threshold):
    if not 0.5 <= threshold <= 1:
        raise ValueError("Threshold must be between 0.5 and 1")
    if train.label.nunique() != 2:
        raise ValueError("Calibration requires both classes")
    if set(train.example_id) & set(test.example_id):
        raise ValueError("Overlapping IDs. Prefix dataset-specific IDs before use.")
    x, y = get_logits(train), get_labels(train)
    z, labels = get_logits(test), get_labels(test)
    methods = {
        "raw": temperature_probabilities(z, 1),
        "temperature": temperature_probabilities(z, fit_temperature(x, y)),
        "platt": platt_probabilities(z, *fit_platt(x, y)),
    }
    results = {}
    for name, probs in methods.items():
        accept = probs.max(axis=1) >= threshold
        correct = probs.argmax(axis=1) == labels
        results[name] = {
            **evaluate_probabilities(labels, probs),
            "threshold": threshold,
            "review_count": int((~accept).sum()),
            "coverage": float(accept.mean()),
            "accepted_accuracy": float(correct[accept].mean()) if accept.any() else None,
        }
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("calibration")
    parser.add_argument("evaluation")
    parser.add_argument("--threshold", type=float, default=0.95)
    args = parser.parse_args()
    print(json.dumps(audit(load(args.calibration), load(args.evaluation), args.threshold),
                     indent=2, allow_nan=False))

