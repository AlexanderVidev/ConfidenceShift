"""Write a separate versioned benchmark for one checkpoint."""
import argparse
from dataclasses import asdict
from importlib.metadata import version
import json
import platform
from uuid import uuid4

import numpy as np

from calibration import (fit_platt, fit_temperature, get_labels, get_logits,
                         platt_probabilities, temperature_probabilities)
from config import (DATASET_REVISIONS, ECE_BINS, MAX_LENGTH,
                    RESULTS_DIR, SEED, BATCH_SIZE)
from metrics import evaluate_probabilities
from registry import checkpoint, LABELS, MODELS
from splits import digest, CAL, SPLITS, checksums, load_splits, validate, PROTOCOL


def protocol(model_id):
    spec = checkpoint(model_id)
    return dict(schema_version=1, model_id=model_id, checkpoint=asdict(spec),
                tokenizer=spec.repo, labels=LABELS, max_length=MAX_LENGTH,
                seed=SEED, split_sha256=checksums(), ece_bins=ECE_BINS)


def probabilities(logits, params):
    if logits.ndim != 2 or logits.shape[1] != 2 or not np.isfinite(logits).all():
        raise ValueError("Expected finite binary logits")
    return {
        "raw": temperature_probabilities(logits, 1),
        "temperature": temperature_probabilities(logits, params["temperature"]),
        "platt": platt_probabilities(logits, params["slope"], params["intercept"]),
    }


def evaluate(frames, model_id, run_id, frozen=None):
    validate(frames, fresh=False)
    x, y = get_logits(frames[CAL]), get_labels(frames[CAL])
    if not np.isfinite(x).all():
        raise ValueError("Invalid calibration logits")
    slope, intercept = fit_platt(x, y)
    params = dict(temperature=fit_temperature(x, y), slope=slope, intercept=intercept)
    if frozen is not None:
        if not np.allclose(list(params.values()), [frozen[k] for k in params],
                           rtol=1e-6, atol=1e-8):
            raise ValueError("Calibration parameters disagree with saved logits")
        params = frozen
    rows = []
    for name in SPLITS[1:]:
        frame = frames[name]
        scores = probabilities(get_logits(frame), params)
        for method, probs in scores.items():
            rows.append(dict(run_id=run_id, model_id=model_id, dataset=frame.dataset.iloc[0],
                             method=method, **evaluate_probabilities(get_labels(frame), probs)))
    return params, rows


def run(model_id, fresh=False, root=RESULTS_DIR / "runs"):
    manifest = protocol(model_id)
    packages = ["numpy", "scipy", "scikit-learn", "pandas"]
    if fresh:
        from load_data import prepare_imdb, prepare_sst2
        frames = dict(zip(SPLITS, (*prepare_sst2(), prepare_imdb()), strict=True))
        validate(frames, fresh=True)
        from inference import load_model, run_inference, set_seed
        set_seed()
        tokenizer, model, device = load_model(model_id)
        timings = []
        for name, frame in frames.items():
            frames[name], stats = run_inference(frame, tokenizer, model, device, name)
            timings.append(stats)
        manifest.update(source="fresh", dataset_revisions=DATASET_REVISIONS,
                        device=str(device), batch_size=BATCH_SIZE, partitions=timings)
        packages += ["torch", "transformers", "datasets"]
    else:
        if model_id != "distilbert":
            raise ValueError("Only DistilBERT has an original study cache. Use --fresh.")
        frames = load_splits()
        manifest.update(source="phase1", dataset_revisions=None,
                        cache_sha256=json.loads((PROTOCOL / "cache.json").read_text()))

    run_id = uuid4().hex
    params, rows = evaluate(frames, model_id, run_id)
    manifest.update(run_id=run_id, parameters=params, python=platform.python_version(),
                    software={p: version(p) for p in packages})
    directory = root / run_id
    directory.mkdir(parents=True)
    for name, frame in frames.items():
        frame.to_csv(directory / f"{name}_logits.csv", index=False)
    manifest["scores_sha256"] = {
        name: digest(directory / f"{name}_logits.csv") for name in frames
    }
    for name, value in [("metrics", rows), ("manifest", manifest)]:
        (directory / f"{name}.json").write_text(json.dumps(value, indent=2, allow_nan=False))
    return directory


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, default="distilbert")
    parser.add_argument("--fresh", action="store_true", help="Download pinned datasets and infer")
    args = parser.parse_args()
    print(run(args.model, args.fresh))
