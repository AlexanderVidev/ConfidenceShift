
import numpy as np
import pandas as pd

from sklearn.metrics import accuracy_score, f1_score
from scipy.special import softmax

from config import ECE_BINS, RESULTS_DIR


def calibration_bins(labels, probabilities, n_bins=ECE_BINS):
    labels = np.asarray(labels)
    probabilities = np.asarray(probabilities)

    predictions = np.argmax(probabilities, axis=1)
    confidence = np.max(probabilities, axis=1)
    correct = (predictions == labels).astype(float)

    bin_ids = np.minimum(
        (confidence * n_bins).astype(int),
        n_bins - 1
    )

    rows = []

    for i in range(n_bins):
        mask = bin_ids == i
        count = int(mask.sum())

        if count > 0:
            bin_accuracy = float(correct[mask].mean())
            bin_confidence = float(confidence[mask].mean())
            gap = abs(bin_accuracy - bin_confidence)
        else:
            bin_accuracy = 0.0
            bin_confidence = 0.0
            gap = 0.0

        rows.append({
            "bin": i + 1,
            "lower": i / n_bins,
            "upper": (i + 1) / n_bins,
            "count": count,
            "accuracy": bin_accuracy,
            "confidence": bin_confidence,
            "gap": gap
        })

    return pd.DataFrame(rows)


def evaluate_probabilities(labels, probabilities, n_bins=ECE_BINS):
    labels = np.asarray(labels, dtype=int)
    probabilities = np.asarray(probabilities, dtype=np.float64)

    assert probabilities.shape == (len(labels), 2)
    assert np.isfinite(probabilities).all()
    assert np.all(probabilities >= 0)
    assert np.all(probabilities <= 1)
    assert np.allclose(probabilities.sum(axis=1), 1.0)

    predictions = np.argmax(probabilities, axis=1)
    confidence = np.max(probabilities, axis=1)

    accuracy = accuracy_score(labels, predictions)

    macro_f1 = f1_score(
        labels,
        predictions,
        labels=[0, 1],
        average="macro",
        zero_division=0
    )

    mean_confidence = float(confidence.mean())

    bins = calibration_bins(
        labels,
        probabilities,
        n_bins
    )

    ece = float(
        ((bins["count"] / len(labels)) * bins["gap"]).sum()
    )

    mce = float(bins["gap"].max())

    true_probabilities = probabilities[
        np.arange(len(labels)),
        labels
    ]

    nll = float(
        -np.log(
            np.clip(true_probabilities, 1e-15, 1.0)
        ).mean()
    )

    brier = float(
        np.mean((probabilities[:, 1] - labels) ** 2)
    )

    return {
        "examples": len(labels),
        "correct": int((predictions == labels).sum()),
        "incorrect": int((predictions != labels).sum()),
        "accuracy": float(accuracy),
        "macro_f1": float(macro_f1),
        "mean_confidence": mean_confidence,
        "ece": ece,
        "mce": mce,
        "nll": nll,
        "brier": brier,
        "overconfidence_gap": mean_confidence - accuracy
    }


def test_metrics():
    labels = np.array([1, 0])

    probabilities = np.array([
        [0.2, 0.8],
        [0.4, 0.6]
    ])

    metrics = evaluate_probabilities(
        labels,
        probabilities
    )

    assert np.isclose(metrics["accuracy"], 0.5)
    assert np.isclose(metrics["mean_confidence"], 0.7)
    assert np.isclose(metrics["ece"], 0.4)
    assert np.isclose(metrics["brier"], 0.2)
    assert np.isclose(metrics["overconfidence_gap"], 0.2)

    print("Metric verification tests passed.")


def main():
    test_metrics()

    partitions = [
        "sst2_calibration",
        "sst2_evaluation",
        "imdb_evaluation"
    ]

    all_metrics = []
    all_bins = []

    for partition in partitions:
        df = pd.read_csv(
            RESULTS_DIR / f"{partition}_logits.csv"
        )

        labels = df["label"].to_numpy()

        logits = df[
            ["logit_0", "logit_1"]
        ].to_numpy(dtype=np.float64)

        probabilities = softmax(logits, axis=1)

        assert np.allclose(
            probabilities,
            df[["prob_negative", "prob_positive"]].to_numpy()
        )

        metrics = evaluate_probabilities(
            labels,
            probabilities
        )

        metrics["partition"] = partition
        metrics["method"] = "Uncalibrated"

        all_metrics.append(metrics)

        bins = calibration_bins(
            labels,
            probabilities
        )

        bins["partition"] = partition
        bins["method"] = "Uncalibrated"

        all_bins.append(bins)

        print("\n" + "=" * 50)
        print(partition.upper())
        print("=" * 50)

        print(f"Examples:           {metrics['examples']}")
        print(f"Correct:            {metrics['correct']}")
        print(f"Incorrect:          {metrics['incorrect']}")
        print(f"Accuracy:           {metrics['accuracy']:.6f}")
        print(f"Macro F1:           {metrics['macro_f1']:.6f}")
        print(f"Mean confidence:    {metrics['mean_confidence']:.6f}")
        print(f"ECE:                {metrics['ece']:.6f}")
        print(f"MCE:                {metrics['mce']:.6f}")
        print(f"NLL:                {metrics['nll']:.6f}")
        print(f"Brier score:        {metrics['brier']:.6f}")
        print(f"Overconfidence gap: {metrics['overconfidence_gap']:.6f}")

    metrics_df = pd.DataFrame(all_metrics)

    metrics_df.to_csv(
        RESULTS_DIR / "baseline_metrics.csv",
        index=False
    )

    bins_df = pd.concat(
        all_bins,
        ignore_index=True
    )

    bins_df.to_csv(
        RESULTS_DIR / "baseline_reliability_bins.csv",
        index=False
    )

    print("\nBASELINE EVALUATION COMPLETED")
    print("Results saved to:", RESULTS_DIR)


if __name__ == "__main__":
    main()
