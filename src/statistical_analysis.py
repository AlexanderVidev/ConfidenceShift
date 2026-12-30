
import numpy as np
import pandas as pd

from config import (
    RESULTS_DIR,
    SEED,
    BOOTSTRAP_SAMPLES,
    ECE_BINS
)

from metrics import evaluate_probabilities


METHODS = [
    "Uncalibrated",
    "Temperature Scaling",
    "Platt Scaling"
]

SPLITS = [
    "sst2_evaluation",
    "imdb_evaluation"
]

METRICS = [
    "accuracy",
    "ece",
    "nll",
    "brier"
]

BIN_COUNTS = [5, 10, 15, 20, 30]


def prepare_predictions(df, split):
    predictions = {}
    reference_ids = None
    reference_labels = None

    for method in METHODS:
        subset = df[
            (df["split"] == split)
            & (df["method"] == method)
        ].sort_values("example_id")

        ids = subset["example_id"].to_numpy()
        labels = subset["label"].to_numpy(dtype=int)

        assert subset["example_id"].is_unique

        if reference_ids is None:
            reference_ids = ids
            reference_labels = labels
        else:
            assert np.array_equal(reference_ids, ids)
            assert np.array_equal(reference_labels, labels)

        predictions[method] = subset[
            ["prob_negative", "prob_positive"]
        ].to_numpy(dtype=np.float64)

    return reference_labels, predictions


def bootstrap_comparisons(labels, predictions, split):
    rng = np.random.default_rng(SEED)
    n = len(labels)

    original = {
        method: evaluate_probabilities(
            labels, predictions[method]
        )
        for method in METHODS
    }

    differences = {
        (method, metric): []
        for method in METHODS[1:]
        for metric in METRICS
    }

    for iteration in range(BOOTSTRAP_SAMPLES):

        # TODO 1: Generate n random indices with replacement.
        indices = rng.integers(0, n, size=n)

        sampled = {
            method: evaluate_probabilities(
                labels[indices],
                predictions[method][indices]
            )
            for method in METHODS
        }

        for method in METHODS[1:]:
            for metric in METRICS:

                # TODO 2: Calculate calibrated minus baseline.
                difference = sampled[method][metric] - sampled["Uncalibrated"][metric]

                differences[(method, metric)].append(
                    difference
                )

        if (iteration + 1) % 500 == 0:
            print(
                f"  Bootstrap: {iteration + 1}"
                f"/{BOOTSTRAP_SAMPLES}"
            )

    rows = []

    for method in METHODS[1:]:
        for metric in METRICS:

            # TODO 3: Calculate the percentile confidence interval.
            lower, upper = np.percentile(differences[(method, metric)], [2.5, 97.5])

            baseline = original["Uncalibrated"][metric]
            calibrated = original[method][metric]

            rows.append({
                "split": split,
                "method": method,
                "metric": metric,
                "baseline_value": baseline,
                "calibrated_value": calibrated,
                "difference": calibrated - baseline,
                "ci_lower": lower,
                "ci_upper": upper
            })

    return rows


def ece_sensitivity(labels, predictions, split):
    rows = []

    for method in METHODS:
        for n_bins in BIN_COUNTS:
            result = evaluate_probabilities(
                labels,
                predictions[method],
                n_bins=n_bins
            )

            rows.append({
                "split": split,
                "method": method,
                "n_bins": n_bins,
                "ece": result["ece"]
            })

    return rows


def main():
    df = pd.read_csv(
        RESULTS_DIR / "calibrated_predictions.csv"
    )

    assert len(df) == 8616

    bootstrap_results = []
    sensitivity_results = []

    for split in SPLITS:
        print("\n" + "=" * 60)
        print(split.upper())
        print("=" * 60)

        labels, predictions = prepare_predictions(
            df, split
        )

        expected = (
            436 if split == "sst2_evaluation"
            else 2000
        )

        assert len(labels) == expected

        print(f"Evaluation examples: {len(labels)}")
        print("Running paired bootstrap...")

        bootstrap_results.extend(
            bootstrap_comparisons(
                labels, predictions, split
            )
        )

        print("Running ECE sensitivity analysis...")

        sensitivity_results.extend(
            ece_sensitivity(
                labels, predictions, split
            )
        )

    bootstrap_df = pd.DataFrame(bootstrap_results)
    sensitivity_df = pd.DataFrame(sensitivity_results)

    assert len(bootstrap_df) == 16
    assert len(sensitivity_df) == 30
    assert not bootstrap_df.isna().any().any()
    assert not sensitivity_df.isna().any().any()

    bootstrap_df.to_csv(
        RESULTS_DIR / "bootstrap_comparisons.csv",
        index=False
    )

    sensitivity_df.to_csv(
        RESULTS_DIR / "ece_sensitivity.csv",
        index=False
    )

    print("\nBOOTSTRAP RESULTS")
    print(
        bootstrap_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}"
        )
    )

    print("\nECE SENSITIVITY RESULTS")
    print(
        sensitivity_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}"
        )
    )

    print("\nSTATISTICAL ANALYSIS COMPLETED")
    print(f"Bootstrap comparisons: {len(bootstrap_df)}")
    print(f"ECE sensitivity comparisons: {len(sensitivity_df)}")
    print(f"Results saved to: {RESULTS_DIR}")


if __name__ == "__main__":
    main()
