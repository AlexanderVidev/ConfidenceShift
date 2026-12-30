
import numpy as np
import pandas as pd

from config import RESULTS_DIR, MAX_LENGTH
from metrics import evaluate_probabilities


METHODS = [
    "Uncalibrated",
    "Temperature Scaling",
    "Platt Scaling"
]

LENGTH_LABELS = [
    "Short (1-128)",
    "Medium (129-256)",
    "Long (257-512)",
    "Truncated (513+)"
]

LENGTH_BINS = [
    0,
    128,
    256,
    MAX_LENGTH,
    np.inf
]


def calculate_group_metrics(subset, method, group):
    assert len(subset) > 0

    labels = subset["label"].to_numpy(dtype=int)

    probabilities = subset[
        ["prob_negative", "prob_positive"]
    ].to_numpy(dtype=np.float64)

    metrics = evaluate_probabilities(
        labels,
        probabilities
    )

    return {
        "method": method,
        "group": group,
        **metrics
    }


def truncation_analysis(df):
    rows = []

    for method in METHODS:
        method_df = df[
            df["method"] == method
        ]

        non_truncated = method_df[
            method_df["truncated"] == False
        ]

        truncated = method_df[
            method_df["truncated"] == True
        ]

        assert len(non_truncated) == 1738
        assert len(truncated) == 262

        rows.append(
            calculate_group_metrics(
                non_truncated,
                method,
                "Non-truncated"
            )
        )

        rows.append(
            calculate_group_metrics(
                truncated,
                method,
                "Truncated"
            )
        )

    return pd.DataFrame(rows)


def length_analysis(df):
    df = df.copy()

    df["length_group"] = pd.cut(
        df["token_length"],
        bins=LENGTH_BINS,
        labels=LENGTH_LABELS,
        right=True,
        include_lowest=False
    )

    assert df["length_group"].notna().all()

    rows = []

    for method in METHODS:
        method_df = df[
            df["method"] == method
        ]

        assert len(method_df) == 2000

        for group in LENGTH_LABELS:
            subset = method_df[
                method_df["length_group"] == group
            ]

            if len(subset) == 0:
                print(f"Empty group: {method} / {group}")
                continue

            rows.append(
                calculate_group_metrics(
                    subset,
                    method,
                    group
                )
            )

    return pd.DataFrame(rows)


def validate_data(df):
    assert len(df) == 6000

    assert not df.duplicated(
        ["example_id", "method"]
    ).any()

    assert set(df["label"].unique()) == {0, 1}

    assert df["token_length"].gt(0).all()

    assert df["truncated"].isin(
        [True, False]
    ).all()

    assert np.array_equal(
        df["truncated"].to_numpy(dtype=bool),
        (df["token_length"] > MAX_LENGTH).to_numpy()
    )

    reference = None

    for method in METHODS:
        subset = df[
            df["method"] == method
        ].sort_values("example_id")

        assert len(subset) == 2000

        assert subset["truncated"].sum() == 262

        current = subset[
            ["example_id", "label",
             "token_length", "truncated"]
        ].reset_index(drop=True)

        if reference is None:
            reference = current
        else:
            assert reference.equals(current)

    print("Data validation passed.")


def print_results(title, df):
    columns = [
        "method",
        "group",
        "examples",
        "accuracy",
        "macro_f1",
        "mean_confidence",
        "ece",
        "nll",
        "brier",
        "overconfidence_gap"
    ]

    print("\n" + "=" * 90)
    print(title)
    print("=" * 90)

    print(
        df[columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}"
        )
    )


def print_truncation_differences(df):
    print("\n" + "=" * 70)
    print("TRUNCATED MINUS NON-TRUNCATED")
    print("=" * 70)

    for method in METHODS:
        subset = df[df["method"] == method]

        full = subset[
            subset["group"] == "Non-truncated"
        ].iloc[0]

        truncated = subset[
            subset["group"] == "Truncated"
        ].iloc[0]

        accuracy_difference = (
            truncated["accuracy"] - full["accuracy"]
        )

        ece_difference = (
            truncated["ece"] - full["ece"]
        )

        confidence_difference = (
            truncated["mean_confidence"]
            - full["mean_confidence"]
        )

        nll_difference = (
            truncated["nll"] - full["nll"]
        )

        print(f"\n{method}")
        print(
            f"  Accuracy difference: "
            f"{accuracy_difference * 100:+.4f} pp"
        )
        print(
            f"  ECE difference: "
            f"{ece_difference * 100:+.4f} pp"
        )
        print(
            f"  Confidence difference: "
            f"{confidence_difference * 100:+.4f} pp"
        )
        print(
            f"  NLL difference: "
            f"{nll_difference:+.6f}"
        )


def main():
    print("Loading calibrated predictions...")

    df = pd.read_csv(
        RESULTS_DIR / "calibrated_predictions.csv"
    )

    assert len(df) == 8616

    imdb = df[
        df["split"] == "imdb_evaluation"
    ].copy()

    validate_data(imdb)

    baseline = imdb[
        imdb["method"] == "Uncalibrated"
    ]

    print("\nOriginal token length distribution:")
    print(baseline["token_length"].describe())

    print("\nTruncation distribution:")
    print(baseline["truncated"].value_counts())

    print("\nRunning truncation analysis...")

    truncation_df = truncation_analysis(imdb)

    print("\nRunning input length analysis...")

    length_df = length_analysis(imdb)

    assert len(truncation_df) == 6
    assert 0 < len(length_df) <= 12

    for method in METHODS:
        assert truncation_df.loc[
            truncation_df["method"] == method,
            "examples"
        ].sum() == 2000

        assert length_df.loc[
            length_df["method"] == method,
            "examples"
        ].sum() == 2000

    assert not truncation_df.isna().any().any()
    assert not length_df.isna().any().any()

    truncation_df.to_csv(
        RESULTS_DIR / "truncation_analysis.csv",
        index=False
    )

    length_df.to_csv(
        RESULTS_DIR / "length_analysis.csv",
        index=False
    )

    print_results(
        "TRUNCATION ANALYSIS",
        truncation_df
    )

    print_results(
        "INPUT LENGTH ANALYSIS",
        length_df
    )

    print_truncation_differences(
        truncation_df
    )

    print("\n" + "=" * 70)
    print("LENGTH AND TRUNCATION ANALYSIS COMPLETED")
    print("=" * 70)

    print(
        f"Truncation comparisons: "
        f"{len(truncation_df)}"
    )

    print(
        f"Length comparisons: "
        f"{len(length_df)}"
    )

    print(f"Results saved to: {RESULTS_DIR}")


if __name__ == "__main__":
    main()
