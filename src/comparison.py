"""Phase 2B paired comparisons on the frozen evaluation sets."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from benchmark import evaluate, probabilities
from calibration import get_labels, get_logits
from config import BOOTSTRAP_SAMPLES, ECE_BINS, SEED, DATASET_REVISIONS
from prediction import validate_manifest
from registry import MODELS
from splits import digest, load_splits, SPLITS, validate


def baseline_check(frames):
    cache = load_splits()
    validate(frames, fresh=False)
    report = {}
    for name, frame in frames.items():
        old, new = get_logits(cache[name]), get_logits(frame)
        if not np.isfinite(new).all():
            raise ValueError("Non-finite DistilBERT logits")
        changed = old.argmax(1) != new.argmax(1)
        if changed.any():
            raise ValueError(f"{name}: investigate changed IDs {frame.example_id[changed].tolist()}")
        report[name] = dict(changed=0, max_logit_delta=float(abs(old-new).max()),
                            mean_logit_delta=float(abs(old-new).mean()),
                            max_confidence_delta=float(abs(cache[name].confidence -
                                                           frame.confidence).max()))
    return report


def workload(ids, labels, probs):
    confidence = probs.max(1)
    wrong = probs.argmax(1) != labels
    order = np.lexsort((ids, -confidence))
    accepted = np.arange(1, len(ids) + 1)
    errors = wrong[order].cumsum()
    curve = pd.DataFrame(dict(accepted=accepted, coverage=accepted / len(ids),
                              mistakes=errors, risk=errors / accepted))
    cutoff = int((confidence >= .95).sum())
    matched = len(ids) * 4 // 5
    summary = {}
    for key, n in [("at95", cutoff), ("top80", matched)]:
        mistakes = int(errors[n-1]) if n else 0
        summary.update({f"{key}_accepted": n, f"{key}_mistakes": mistakes,
                        f"{key}_coverage": n / len(ids),
                        f"{key}_risk": mistakes / n if n else None})
    return summary, curve


def paired_intervals(labels, scores, samples=BOOTSTRAP_SAMPLES):
    # One index draw per replicate across all methods. ECE is the sum of
    # absolute within-bin residual totals divided by the sample size.
    n = len(labels)
    rng = np.random.default_rng(SEED)
    parts = {}
    for method, p in scores.items():
        confidence = p.max(1)
        correct = (p.argmax(1) == labels).astype(float)
        bins = np.minimum((confidence * ECE_BINS).astype(int), ECE_BINS - 1)
        parts[method] = (bins, correct - confidence, {
            "accuracy": correct,
            "nll": -np.log(p[np.arange(n), labels].clip(1e-15, 1)),
            "brier": (p[:, 1] - labels)**2,
        })
    values = {method: [] for method in scores}
    for start in range(0, samples, 64):
        size = min(64, samples-start)
        idx = rng.integers(n, size=(size, n))
        for method, (bins, residual, columns) in parts.items():
            group = bins[idx] + ECE_BINS * np.arange(size)[:, None]
            totals = np.bincount(group.ravel(), residual[idx].ravel(),
                                 minlength=size * ECE_BINS).reshape(size, ECE_BINS)
            batch = {k: v[idx].mean(1) for k, v in columns.items()}
            batch["ece"] = abs(totals).sum(1) / n
            values[method].append(pd.DataFrame(batch))
    estimates = {k: pd.concat(v, ignore_index=True) for k, v in values.items()}
    return {k: (v - estimates["raw"]).quantile([.025, .975]).to_dict("list")
            for k, v in estimates.items() if k != "raw"}


def read_run(directory, model):
    manifest = json.loads((directory / "manifest.json").read_text())
    validate_manifest(manifest, model)
    if (manifest["run_id"] != directory.name or manifest.get("source") != "fresh"
            or manifest.get("dataset_revisions") != DATASET_REVISIONS):
        raise ValueError("Expected a fresh run on pinned datasets")
    hashes = {name: digest(directory / f"{name}_logits.csv") for name in SPLITS}
    if "scores_sha256" in manifest and manifest["scores_sha256"] != hashes:
        raise ValueError("Run scores changed")
    frames = {name: pd.read_csv(directory / f"{name}_logits.csv", float_precision="round_trip")
              for name in SPLITS}
    validate(frames, fresh=False)
    # First two v1 runs predate score digests. Recheck the metrics saved
    # during inference as an independent consistency check for all runs.
    _, rows = evaluate(frames, model, directory.name, frozen=manifest["parameters"])
    original = json.loads((directory / "metrics.json").read_text())
    pd.testing.assert_frame_equal(pd.DataFrame(rows), pd.DataFrame(original),
                                  atol=1e-10, rtol=1e-8)
    return manifest, frames


def summary_table(rows):
    lines = ["# Calibration results", "",
             "On IMDb, temperature scaling produced the following changes.", "",
             "| Checkpoint | Raw ECE | Scaled ECE | Raw accepted at 95% | Scaled accepted at 95% | Changed labels |",
             "|---|---:|---:|---:|---:|---:|"]
    for model in MODELS:
        subset = {r["method"]: r for r in rows if r["model_id"] == model and r["dataset"] == "IMDb"}
        raw, scaled = subset["raw"], subset["temperature"]
        lines.append(f"| {model} | {raw['ece']:.2%} | {scaled['ece']:.2%} | "
                     f"{raw['at95_accepted']} | {scaled['at95_accepted']} | "
                     f"{scaled['changed_predictions']} |")
    lines.extend(["", "A positive temperature divides every binary logit margin by the same",
                  "constant. This preserves the sign and ranking by absolute margin.",
                  "Confidence can still cross 95%, changing review volume. Compare top80_risk",
                  "in comparison.csv to hold the accepted count fixed. Platt scaling also fits",
                  "an intercept and can change decisions. These findings apply to the pinned",
                  "checkpoints. Their training and validation histories may differ.", ""])
    return "\n".join(lines)


def accuracy_interval(correct, n):
    """Two-sided Wilson score interval for a binomial proportion."""
    z = 1.959963984540054
    p = correct / n
    center = (p + z*z/(2*n)) / (1 + z*z/n)
    radius = z * np.sqrt((p*(1-p) + z*z/(4*n))/n) / (1 + z*z/n)
    return max(0, center-radius), min(1, center+radius)


def compare(directories, output):
    write_report(((m, *read_run(d, m)) for m, d in zip(MODELS, directories, strict=True)), output)


def write_report(runs, output):
    rows, curves, intervals = [], [], []
    for model, manifest, frames in runs:
        if model == "distilbert":
            check = baseline_check(frames)
        params, metrics = evaluate(frames, model, manifest["run_id"], frozen=manifest["parameters"])
        for split in SPLITS[1:]:
            frame = frames[split]
            timing = next(t for t in manifest["partitions"] if t["partition"] == split)
            labels = get_labels(frame)
            scores = probabilities(get_logits(frame), params)
            bounds = paired_intervals(labels, scores)
            dataset = frame.dataset.iloc[0]
            base = next(r for r in metrics if r["dataset"] == dataset and r["method"] == "raw")
            for row in metrics:
                if row["dataset"] != dataset:
                    continue
                method = row["method"]
                keys = {k: row[k] for k in ("run_id", "dataset", "model_id", "method")}
                probs = scores[method]
                summary, curve = workload(frame.example_id.to_numpy(), labels, probs)
                curves.append(curve.assign(**keys))
                changed = int((probs.argmax(1) != scores["raw"].argmax(1)).sum())
                low, high = accuracy_interval(row["correct"], len(labels))
                rows.append(dict(**row, **summary, changed_predictions=changed,
                                 accuracy_low=low, accuracy_high=high,
                                 at95_rejected=len(labels)-summary["at95_accepted"],
                                 elapsed_seconds=timing["elapsed_seconds"],
                                 examples_per_second=timing["examples_per_second"],
                                 truncated=timing["truncated_examples"], device=manifest["device"]))
                for metric, (low, high) in bounds.get(method, {}).items():
                    intervals.append(dict(**keys, metric=metric, delta=row[metric]-base[metric],
                                          low=low, high=high, samples=BOOTSTRAP_SAMPLES))
    output.mkdir(parents=True, exist_ok=False)
    (output / "summary.md").write_text(summary_table(rows))
    pd.DataFrame(rows).to_csv(output / "comparison.csv", index=False)
    pd.concat(curves).to_csv(output / "risk_coverage.csv", index=False)
    pd.DataFrame(intervals).to_csv(output / "intervals.csv", index=False)
    (output / "baseline.json").write_text(json.dumps(check, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--runs", nargs=3, type=Path, metavar=("DISTILBERT", "BERT", "ROBERTA"))
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output directory")
    directories = args.runs
    if directories is None:
        from benchmark import run
        directories = []
        for model in MODELS:
            directory = run(model, fresh=True)
            print(directory, flush=True)
            if model == "distilbert":
                print(baseline_check(read_run(directory, model)[1]), flush=True)
            directories.append(directory)
    compare(directories, args.output)
