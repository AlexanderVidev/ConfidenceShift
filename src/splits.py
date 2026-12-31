"""Frozen Phase 1 membership, in inference order."""
import hashlib
import json

import pandas as pd

from config import ROOT_DIR, RESULTS_DIR

PROTOCOL = ROOT_DIR / "protocol"
CAL = "sst2_calibration"
SPLITS = (CAL, "sst2_evaluation", "imdb_evaluation")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checksums():
    return {name: digest(PROTOCOL / f"{name}.csv") for name in SPLITS}


def validate(frames, fresh):
    seen = set()
    calibration_text = set()
    for name in SPLITS:
        frame = frames[name]
        expected = pd.read_csv(PROTOCOL / f"{name}.csv")
        if not expected.equals(frame[expected.columns].reset_index(drop=True)):
            raise ValueError(f"{name}: IDs, order, labels or partition differ from baseline")
        keys = set(zip(frame.dataset, frame.example_id))
        if len(keys) != len(frame) or seen.intersection(keys):
            raise ValueError(f"{name}: duplicate or overlapping IDs")
        seen.update(keys)
        if fresh:
            texts = set(frame.text.str.normalize("NFKC").str.casefold().str.split().str.join(" "))
            if "" in texts or frame.text.isna().any() or texts & calibration_text:
                raise ValueError(f"{name}: empty text or calibration leakage")
            if name == CAL:
                calibration_text = texts


def load_splits(directory=None):
    frames = {}
    hashes = json.loads((PROTOCOL / "cache.json").read_text())
    for name in SPLITS:
        if directory is None:
            path = RESULTS_DIR / f"{name}_logits.csv"
            if digest(path) != hashes[name]:
                raise ValueError(f"{name}: cached scores changed")
        else:
            path = directory / f"{name}.csv"
        frames[name] = pd.read_csv(path, keep_default_na=False)
    validate(frames, directory is not None)
    return frames
