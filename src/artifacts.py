"""The checked-in release contains scores and provenance only."""
import json
from pathlib import Path

import pandas as pd

from config import ROOT_DIR, DATASET_REVISIONS
from prediction import validate_manifest
from registry import checkpoint, MODELS
from splits import SPLITS, digest, validate

ROOT = ROOT_DIR / "artifacts"


def manifest_for(model):
    checkpoint(model)
    directory = ROOT / model
    path = directory / "manifest.json"
    if digest(path) != json.loads((ROOT / "index.json").read_text())[model]:
        raise ValueError("Manifest checksum mismatch")
    manifest = json.loads(path.read_text())
    validate_manifest(manifest, model)
    if manifest["source"] != "fresh" or manifest["dataset_revisions"] != DATASET_REVISIONS:
        raise ValueError("Wrong dataset version")
    return manifest


def scores_for(model):
    manifest = manifest_for(model)
    frames = {}
    for split in SPLITS:
        path = ROOT / model / f"{split}_logits.csv"
        if digest(path) != manifest["scores_sha256"][split]:
            raise ValueError("Score checksum mismatch")
        frames[split] = pd.read_csv(path, float_precision="round_trip")
    validate(frames, fresh=False)
    return manifest, frames


def package(directory: Path, model):
    from comparison import read_run
    manifest, frames = read_run(directory, model)
    target = ROOT / model
    target.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for split, frame in frames.items():
        path = target / f"{split}_logits.csv"
        frame[["example_id", "dataset", "partition", "label", "logit_0", "logit_1",
               "confidence", "token_length", "truncated"]].to_csv(path, index=False)
        hashes[split] = digest(path)
    manifest["scores_sha256"] = hashes
    (target / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    index = {m: digest(ROOT / m / "manifest.json") for m in MODELS
             if (ROOT / m / "manifest.json").exists()}
    (ROOT / "index.json").write_text(json.dumps(index, indent=2) + "\n")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    package(args.directory, args.model)
