
import numpy as np
import pandas as pd

from config import RESULTS_DIR, THRESHOLDS


METHODS = [
    "Uncalibrated",
    "Temperature Scaling",
    "Platt Scaling"
]

EVALUATION_SPLITS = [
    "sst2_evaluation",
    "imdb_evaluation"
]


def evaluate_thresholds(df):
    confidence = df["confidence"].to_numpy()
    correct = (
        df["prediction"] == df["label"]
    ).to_numpy()

    total = len(df)
    rows = []

    for threshold in THRESHOLDS:
        accepted = confidence >= threshold

        count = int(accepted.sum())
        correct_count = int(correct[accepted].sum())
        incorrect_count = count - correct_count

        coverage = count / total

        selective_accuracy = (
            correct_count / count
            if count > 0 else np.nan
        )

        risk = (
            1.0 - selective_accuracy
            if count > 0 else np.nan
        )

        rows.append({
            "threshold": threshold,
            "total_examples": total,
            "accepted": count,
            "rejected": total - count,
            "correct_accepted": correct_count,
            "incorrect_accepted": incorrect_count,
            "coverage": coverage,
            "selective_accuracy": selective_accuracy,
            "risk": risk,
            "accuracy_gain": (
                selective_accuracy - correct.mean()
            )
        })

    return pd.DataFrame(rows)


def risk_coverage_curve(df):
    # Sort from highest to lowest confidence.
    # Use example ID as a deterministic tie-breaker.
    ordered = df.sort_values(
        ["confidence", "example_id"],
        ascending=[False, True]
    )

    correct = (
        ordered["prediction"] == ordered["label"]
    ).to_numpy()

    errors = (~correct).astype(int)

    accepted = np.arange(1, len(df) + 1)

    cumulative_errors = np.cumsum(errors)

    coverage = accepted / len(df)
    risk = cumulative_errors / accepted

    return pd.DataFrame({
        "accepted": accepted,
        "coverage": coverage,
        "risk": risk,
        "selective_accuracy": 1.0 - risk
    })


def test_abstention():
    df = pd.DataFrame({
        "example_id": [0, 1, 2, 3],
        "label": [1, 0, 1, 0],
        "prediction": [1, 0, 0, 1],
        "confidence": [0.99, 0.95, 0.80, 0.60]
    })

    curve = risk_coverage_curve(df)

    assert np.isclose(curve.iloc[-1]["coverage"], 1.0)
    assert np.isclose(curve.iloc[-1]["risk"], 0.5)

    thresholds = evaluate_thresholds(df)

    first = thresholds.iloc[0]

    assert first["accepted"] == 4
    assert np.isclose(first["selective_accuracy"], 0.5)

    high = thresholds.loc[
        np.isclose(thresholds["threshold"], 0.95)
    ].iloc[0]

    assert high["accepted"] == 2
    assert np.isclose(high["coverage"], 0.5)
    assert np.isclose(high["selective_accuracy"], 1.0)

    print("Abstention verification tests passed.")


def main():
    test_abstention()

    df = pd.read_csv(
        RESULTS_DIR / "calibrated_predictions.csv"
    )

    assert len(df) == 8616
    assert df["confidence"].between(0.5, 1.0).all()

    all_thresholds = []
    all_curves = []
    all_summaries = []

    for split in EVALUATION_SPLITS:
        for method in METHODS:

            subset = df[
                (df["split"] == split)
                & (df["method"] == method)
            ].copy()

            expected_size = (
                436 if split == "sst2_evaluation"
                else 2000
            )

            assert len(subset) == expected_size
            assert subset["example_id"].is_unique

            thresholds = evaluate_thresholds(subset)

            thresholds["split"] = split
            thresholds["method"] = method

            all_thresholds.append(thresholds)

            curve = risk_coverage_curve(subset)

            curve["split"] = split
            curve["method"] = method

            all_curves.append(curve)

            full_accuracy = float(
                (
                    subset["prediction"]
                    == subset["label"]
                ).mean()
            )

            assert np.isclose(
                curve.iloc[-1]["selective_accuracy"],
                full_accuracy
            )

            # Discrete area under the risk-coverage curve.
            aurc = float(curve["risk"].mean())

            all_summaries.append({
                "split": split,
                "method": method,
                "examples": len(subset),
                "full_accuracy": full_accuracy,
                "aurc": aurc
            })

            print("\n" + "=" * 70)
            print(f"{split.upper()} | {method}")
            print("=" * 70)

            columns = [
                "threshold",
                "accepted",
                "rejected",
                "coverage",
                "selective_accuracy",
                "risk"
            ]

            print(
                thresholds[columns].to_string(
                    index=False,
                    float_format=lambda x: f"{x:.6f}"
                )
            )

            print(f"\nAURC: {aurc:.8f}")

    thresholds_df = pd.concat(
        all_thresholds,
        ignore_index=True
    )

    curves_df = pd.concat(
        all_curves,
        ignore_index=True
    )

    summaries_df = pd.DataFrame(all_summaries)

    assert len(thresholds_df) == 42
    assert len(curves_df) == 7308
    assert len(summaries_df) == 6

    thresholds_df.to_csv(
        RESULTS_DIR / "abstention_metrics.csv",
        index=False
    )

    curves_df.to_csv(
        RESULTS_DIR / "risk_coverage_curves.csv",
        index=False
    )

    summaries_df.to_csv(
        RESULTS_DIR / "aurc_summary.csv",
        index=False
    )

    print("\n" + "=" * 70)
    print("AURC SUMMARY")
    print("=" * 70)

    print(
        summaries_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.8f}"
        )
    )

    print("\nABSTENTION EXPERIMENTS COMPLETED")
    print(f"Threshold comparisons: {len(thresholds_df)}")
    print(f"Risk-coverage records: {len(curves_df)}")
    print(f"Results saved to: {RESULTS_DIR}")


if __name__ == "__main__":
    main()
