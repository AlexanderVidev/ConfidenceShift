
import json

import numpy as np
import pandas as pd

from scipy.optimize import minimize_scalar
from scipy.special import softmax, expit
from sklearn.linear_model import LogisticRegression

from config import RESULTS_DIR, SEED
from metrics import evaluate_probabilities, calibration_bins


def temperature_probabilities(logits, temperature):
    assert temperature > 0
    return softmax(logits / temperature, axis=1)


def fit_temperature(logits, labels):
    margins = logits[:, 1] - logits[:, 0]

    def objective(log_temperature):
        temperature = np.exp(log_temperature)
        scaled = margins / temperature

        return float(
            np.mean(
                np.logaddexp(0, scaled) - labels * scaled
            )
        )

    result = minimize_scalar(
        objective,
        bounds=(-5, 5),
        method="bounded",
        options={"xatol": 1e-10}
    )

    assert result.success

    temperature = float(np.exp(result.x))

    assert np.isfinite(temperature)
    assert temperature > 0

    return temperature


def fit_platt(logits, labels):
    margins = (
        logits[:, 1] - logits[:, 0]
    ).reshape(-1, 1)

    model = LogisticRegression(
        penalty=None,
        solver="lbfgs",
        max_iter=1000,
        tol=1e-10,
        random_state=SEED
    )

    model.fit(margins, labels)

    assert model.n_iter_[0] < model.max_iter

    slope = float(model.coef_[0, 0])
    intercept = float(model.intercept_[0])

    assert np.isfinite(slope)
    assert np.isfinite(intercept)

    return slope, intercept


def platt_probabilities(logits, slope, intercept):
    margins = logits[:, 1] - logits[:, 0]

    positive = expit(slope * margins + intercept)

    return np.column_stack([
        1.0 - positive,
        positive
    ])


def get_logits(df):
    return df[
        ["logit_0", "logit_1"]
    ].to_numpy(dtype=np.float64)


def get_labels(df):
    return df["label"].to_numpy(dtype=int)


def test_calibration():
    logits = np.array([
        [2.0, 4.0],
        [4.0, 1.0],
        [1.0, 2.0]
    ])

    baseline = softmax(logits, axis=1)

    assert np.allclose(
        temperature_probabilities(logits, 1.0),
        baseline
    )

    assert np.allclose(
        platt_probabilities(logits, 1.0, 0.0),
        baseline
    )

    scaled = temperature_probabilities(logits, 2.0)

    assert np.array_equal(
        baseline.argmax(axis=1),
        scaled.argmax(axis=1)
    )

    assert np.all(
        scaled.max(axis=1) <= baseline.max(axis=1)
    )

    assert np.allclose(
        scaled.sum(axis=1),
        1.0
    )

    print("Calibration verification tests passed.")


def main():
    test_calibration()

    calibration = pd.read_csv(
        RESULTS_DIR / "sst2_calibration_logits.csv"
    )

    assert len(calibration) == 436
    assert calibration["partition"].eq(
        "calibration"
    ).all()

    cal_logits = get_logits(calibration)
    cal_labels = get_labels(calibration)

    print("\nFitting temperature scaling...")
    temperature = fit_temperature(
        cal_logits,
        cal_labels
    )

    print("Fitting Platt scaling...")
    slope, intercept = fit_platt(
        cal_logits,
        cal_labels
    )

    print("\nLearned calibration parameters:")
    print(f"Temperature:     {temperature:.8f}")
    print(f"Platt slope:     {slope:.8f}")
    print(f"Platt intercept: {intercept:.8f}")

    parameters = {
        "temperature": temperature,
        "platt_slope": slope,
        "platt_intercept": intercept,
        "fitting_partition": "sst2_calibration",
        "fitting_examples": len(calibration),
        "objective": "negative_log_likelihood",
        "seed": SEED
    }

    with open(
        RESULTS_DIR / "calibration_parameters.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(parameters, file, indent=4)

    partitions = [
        "sst2_calibration",
        "sst2_evaluation",
        "imdb_evaluation"
    ]

    all_metrics = []
    all_bins = []
    all_predictions = []

    for partition in partitions:
        df = pd.read_csv(
            RESULTS_DIR / f"{partition}_logits.csv"
        )

        logits = get_logits(df)
        labels = get_labels(df)

        baseline = softmax(logits, axis=1)

        methods = {
            "Uncalibrated": baseline,

            "Temperature Scaling":
                temperature_probabilities(
                    logits,
                    temperature
                ),

            "Platt Scaling":
                platt_probabilities(
                    logits,
                    slope,
                    intercept
                )
        }

        # Temperature scaling must preserve predictions.
        assert np.array_equal(
            methods["Temperature Scaling"].argmax(axis=1),
            baseline.argmax(axis=1)
        )

        for method, probabilities in methods.items():
            metrics = evaluate_probabilities(
                labels,
                probabilities
            )

            metrics["partition"] = partition
            metrics["method"] = method

            predictions = probabilities.argmax(axis=1)

            metrics["changed_predictions"] = int(
                (
                    predictions != baseline.argmax(axis=1)
                ).sum()
            )

            all_metrics.append(metrics)

            bins = calibration_bins(
                labels,
                probabilities
            )

            bins["partition"] = partition
            bins["method"] = method

            all_bins.append(bins)

            result = df.copy()

            result["split"] = partition
            result["method"] = method

            result["prob_negative"] = probabilities[:, 0]
            result["prob_positive"] = probabilities[:, 1]

            result["prediction"] = predictions
            result["confidence"] = probabilities.max(axis=1)

            result["correct"] = (
                predictions == labels
            )

            all_predictions.append(result)

    metrics_df = pd.DataFrame(all_metrics)

    bins_df = pd.concat(
        all_bins,
        ignore_index=True
    )

    predictions_df = pd.concat(
        all_predictions,
        ignore_index=True
    )

    assert len(metrics_df) == 9
    assert len(predictions_df) == 8616

    assert not predictions_df.duplicated(
        ["dataset", "example_id", "method"]
    ).any()

    # Both fitted methods should minimize calibration NLL
    # at least as well as the original probabilities.
    fit_metrics = metrics_df[
        metrics_df["partition"] == "sst2_calibration"
    ]

    baseline_nll = fit_metrics.loc[
        fit_metrics["method"] == "Uncalibrated",
        "nll"
    ].iloc[0]

    assert (
        fit_metrics["nll"] <= baseline_nll + 1e-7
    ).all()

    metrics_df.to_csv(
        RESULTS_DIR / "calibration_metrics.csv",
        index=False
    )

    bins_df.to_csv(
        RESULTS_DIR / "calibration_reliability_bins.csv",
        index=False
    )

    predictions_df.to_csv(
        RESULTS_DIR / "calibrated_predictions.csv",
        index=False
    )

    display_columns = [
        "method",
        "accuracy",
        "macro_f1",
        "mean_confidence",
        "ece",
        "nll",
        "brier",
        "overconfidence_gap",
        "changed_predictions"
    ]

    for partition in partitions:
        print("\n" + "=" * 70)
        print(partition.upper())
        print("=" * 70)

        subset = metrics_df[
            metrics_df["partition"] == partition
        ]

        print(
            subset[display_columns].to_string(
                index=False,
                float_format=lambda x: f"{x:.6f}"
            )
        )

    print("\nCALIBRATION COMPLETED SUCCESSFULLY")
    print(f"Metric comparisons: {len(metrics_df)}")
    print(f"Prediction records: {len(predictions_df)}")
    print(f"Results saved to: {RESULTS_DIR}")


if __name__ == "__main__":
    main()
