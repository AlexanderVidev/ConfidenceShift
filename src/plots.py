
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from config import RESULTS_DIR, FIGURES_DIR


METHODS = [
    "Uncalibrated",
    "Temperature Scaling",
    "Platt Scaling"
]

SPLITS = [
    "sst2_evaluation",
    "imdb_evaluation"
]

DATASET_NAMES = {
    "sst2_evaluation": "SST-2",
    "imdb_evaluation": "IMDb"
}

COLORS = {
    "Uncalibrated": "#D55E00",
    "Temperature Scaling": "#0072B2",
    "Platt Scaling": "#009E73"
}

SHORT_NAMES = {
    "Uncalibrated": "Uncalibrated",
    "Temperature Scaling": "Temperature",
    "Platt Scaling": "Platt"
}

MARKERS = {
    "Uncalibrated": "o",
    "Temperature Scaling": "s",
    "Platt Scaling": "^"
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 10,
    "legend.fontsize": 9,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.2,
    "axes.axisbelow": True,
    "pdf.fonttype": 42
})


def save_figure(fig, name):
    for extension in ["pdf", "png"]:
        path = FIGURES_DIR / f"{name}.{extension}"

        fig.savefig(
            path,
            bbox_inches="tight",
            facecolor="white",
            dpi=300
        )

        print(f"Saved: {path.name}")

    plt.close(fig)


def plot_reliability():
    df = pd.read_csv(
        RESULTS_DIR / "calibration_reliability_bins.csv"
    )

    fig, axes = plt.subplots(
        2, 3,
        figsize=(11, 7),
        sharex=True,
        sharey=True,
        constrained_layout=True
    )

    for row, split in enumerate(SPLITS):
        for col, method in enumerate(METHODS):
            ax = axes[row, col]

            subset = df[
                (df["partition"] == split)
                & (df["method"] == method)
                & (df["count"] > 0)
            ].sort_values("confidence")

            ece = (
                subset["count"] * subset["gap"]
            ).sum() / subset["count"].sum()

            ax.plot(
                [0.5, 1.0],
                [0.5, 1.0],
                linestyle="--",
                color="gray",
                linewidth=1.5,
                label="Perfect calibration"
            )

            sizes = (
                20 + 180
                * subset["count"]
                / subset["count"].max()
            )

            ax.scatter(
                subset["confidence"],
                subset["accuracy"],
                s=sizes,
                color=COLORS[method],
                alpha=0.8,
                edgecolors="white",
                linewidth=0.5
            )

            ax.set_title(
                f"{DATASET_NAMES[split]} | "
                f"{SHORT_NAMES[method]}"
            )

            ax.text(
                0.53, 0.07,
                f"ECE = {ece:.3f}",
                transform=ax.transAxes
            )

            ax.set_xlim(0.5, 1.01)
            ax.set_ylim(0, 1.02)

            if row == 1:
                ax.set_xlabel("Mean confidence")

            if col == 0:
                ax.set_ylabel("Observed accuracy")

    fig.suptitle(
        "Reliability Before and After Calibration",
        fontsize=14
    )

    save_figure(
        fig,
        "figure1_reliability_diagrams"
    )


def plot_calibration_metrics():
    df = pd.read_csv(
        RESULTS_DIR / "calibration_metrics.csv"
    )

    fig, axes = plt.subplots(
        1, 3,
        figsize=(11, 3.8),
        constrained_layout=True
    )

    metrics = [
        ("ece", "Expected Calibration Error"),
        ("nll", "Negative Log-Likelihood"),
        ("brier", "Brier Score")
    ]

    x = np.arange(len(SPLITS))
    width = 0.24

    for ax, (metric, title) in zip(axes, metrics):
        for i, method in enumerate(METHODS):

            values = []

            for split in SPLITS:
                row = df[
                    (df["partition"] == split)
                    & (df["method"] == method)
                ].iloc[0]

                values.append(row[metric])

            bars = ax.bar(
                x + (i - 1) * width,
                values,
                width,
                color=COLORS[method],
                label=SHORT_NAMES[method]
            )

            ax.bar_label(
                bars,
                fmt="%.3f",
                fontsize=7,
                padding=2
            )

        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels(["SST-2", "IMDb"])
        ax.set_ylim(bottom=0)
        ax.margins(y=0.18)

    axes[0].legend(loc="upper left")

    fig.suptitle(
        "Calibration Metric Comparison",
        fontsize=14
    )

    save_figure(
        fig,
        "figure2_calibration_metrics"
    )


def plot_risk_coverage():
    df = pd.read_csv(
        RESULTS_DIR / "risk_coverage_curves.csv"
    )

    summary = pd.read_csv(
        RESULTS_DIR / "aurc_summary.csv"
    )

    fig, axes = plt.subplots(
        1, 2,
        figsize=(9, 4),
        sharey=True,
        constrained_layout=True
    )

    for ax, split in zip(axes, SPLITS):
        for method in METHODS:
            subset = df[
                (df["split"] == split)
                & (df["method"] == method)
            ].sort_values("coverage")

            aurc = summary.loc[
                (summary["split"] == split)
                & (summary["method"] == method),
                "aurc"
            ].iloc[0]

            linestyle = (
                "--"
                if method == "Temperature Scaling"
                else "-"
            )

            ax.plot(
                subset["coverage"],
                subset["risk"],
                color=COLORS[method],
                linestyle=linestyle,
                linewidth=2,
                label=(
                    f"{SHORT_NAMES[method]} "
                    f"({aurc:.4f})"
                )
            )

        ax.set_title(DATASET_NAMES[split])
        ax.set_xlabel("Coverage")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, float(df["risk"].max()) * 1.08)
        ax.xaxis.set_major_formatter(
            PercentFormatter(1.0)
        )

        ax.yaxis.set_major_formatter(
            PercentFormatter(1.0)
        )

        ax.legend(
            title="Method (AURC)",
            loc="upper left"
        )

    axes[0].set_ylabel("Selective risk")

    fig.suptitle(
        "Risk-Coverage Trade-off",
        fontsize=14
    )

    save_figure(
        fig,
        "figure3_risk_coverage"
    )


def plot_input_length():
    df = pd.read_csv(
        RESULTS_DIR / "length_analysis.csv"
    )

    groups = [
        "Short (1-128)",
        "Medium (129-256)",
        "Long (257-512)",
        "Truncated (513+)"
    ]

    labels = [
        "1-128",
        "129-256",
        "257-512",
        "513+"
    ]

    fig, axes = plt.subplots(
        1, 2,
        figsize=(10, 4),
        constrained_layout=True
    )

    x = np.arange(len(groups))
    width = 0.24

    for ax, metric, title in [
        (axes[0], "accuracy", "Accuracy"),
        (axes[1], "ece", "Calibration Error")
    ]:
        for i, method in enumerate(METHODS):
            subset = df[
                df["method"] == method
            ].set_index("group")

            values = [
                subset.loc[group, metric]
                for group in groups
            ]

            ax.bar(
                x + (i - 1) * width,
                values,
                width,
                color=COLORS[method],
                label=SHORT_NAMES[method]
            )

        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_xlabel("Original token length")
        ax.set_title(title)
        ax.yaxis.set_major_formatter(
            PercentFormatter(1.0)
        )

        ax.set_ylim(bottom=0)

    axes[0].set_ylim(0, 1)
    axes[0].legend(loc="lower left")

    fig.suptitle(
        "IMDb Performance by Input Length",
        fontsize=14
    )

    save_figure(
        fig,
        "figure4_input_length"
    )


def plot_ece_sensitivity():
    df = pd.read_csv(
        RESULTS_DIR / "ece_sensitivity.csv"
    )

    fig, axes = plt.subplots(
        1, 2,
        figsize=(9, 4),
        sharey=True,
        constrained_layout=True
    )

    for ax, split in zip(axes, SPLITS):
        for method in METHODS:

            subset = df[
                (df["split"] == split)
                & (df["method"] == method)
            ].sort_values("n_bins")

            ax.plot(
                subset["n_bins"],
                subset["ece"],
                marker=MARKERS[method],
                color=COLORS[method],
                linewidth=2,
                label=SHORT_NAMES[method]
            )

        ax.set_title(DATASET_NAMES[split])
        ax.set_xlabel("Number of confidence bins")
        ax.set_xticks([5, 10, 15, 20, 30])
        ax.set_ylim(0, float(df["ece"].max()) * 1.08)

        ax.yaxis.set_major_formatter(
            PercentFormatter(1.0)
        )

        ax.legend()

    axes[0].set_ylabel("Expected Calibration Error")

    fig.suptitle(
        "Sensitivity to ECE Bin Count",
        fontsize=14
    )

    save_figure(
        fig,
        "figure5_ece_sensitivity"
    )


def plot_bootstrap_intervals():
    df = pd.read_csv(
        RESULTS_DIR / "bootstrap_comparisons.csv"
    )

    fig, axes = plt.subplots(
        2, 2,
        figsize=(11, 7),
        constrained_layout=True
    )

    metrics = [
        ("accuracy", "Accuracy"),
        ("ece", "ECE"),
        ("nll", "NLL"),
        ("brier", "Brier Score")
    ]

    for ax, (metric, title) in zip(
        axes.flat, metrics
    ):
        subset = df[
            df["metric"] == metric
        ].copy()

        positions = np.arange(len(subset))
        labels = []

        for position, (_, row) in zip(
            positions, subset.iterrows()
        ):
            difference = row["difference"]
            lower = row["ci_lower"]
            upper = row["ci_upper"]

            color = COLORS[row["method"]]

            ax.hlines(
                position,
                lower,
                upper,
                color=color,
                linewidth=2
            )

            ax.scatter(
                difference,
                position,
                color=color,
                marker=MARKERS[row["method"]],
                s=45,
                zorder=3
            )

            labels.append(
                f"{DATASET_NAMES[row['split']]} "
                f"{SHORT_NAMES[row['method']]}"
            )

        ax.axvline(
            0,
            color="gray",
            linestyle="--",
            linewidth=1.5
        )

        ax.set_yticks(positions)
        ax.set_yticklabels(labels)
        ax.invert_yaxis()
        ax.set_title(title)
        ax.set_xlabel(
            "Calibrated minus uncalibrated"
        )

    fig.suptitle(
        "Paired Bootstrap Differences "
        "with 95% Confidence Intervals",
        fontsize=14
    )

    save_figure(
        fig,
        "figure6_bootstrap_intervals"
    )


def plot_abstention():
    df = pd.read_csv(
        RESULTS_DIR / "abstention_metrics.csv"
    )

    fig, axes = plt.subplots(
        2, 2,
        figsize=(10, 7),
        sharex=True,
        constrained_layout=True
    )

    for row, split in enumerate(SPLITS):
        for col, metric in enumerate([
            "selective_accuracy",
            "coverage"
        ]):
            ax = axes[row, col]

            for method in METHODS:
                subset = df[
                    (df["split"] == split)
                    & (df["method"] == method)
                ].sort_values("threshold")

                ax.plot(
                    subset["threshold"],
                    subset[metric],
                    marker=MARKERS[method],
                    color=COLORS[method],
                    linewidth=2,
                    label=SHORT_NAMES[method]
                )

            metric_name = (
                "Selective Accuracy"
                if metric == "selective_accuracy"
                else "Coverage"
            )

            ax.set_title(
                f"{DATASET_NAMES[split]} | "
                f"{metric_name}"
            )

            ax.set_ylabel(metric_name)

            ax.yaxis.set_major_formatter(
                PercentFormatter(1.0)
            )

            ax.xaxis.set_major_formatter(
                PercentFormatter(1.0)
            )

            ax.set_ylim(
                (0.8, 1.01)
                if metric == "selective_accuracy"
                else (0, 1.02)
            )

            if row == 1:
                ax.set_xlabel(
                    "Minimum confidence threshold"
                )

            if row == 0 and col == 0:
                ax.legend(loc="lower right")

    fig.suptitle(
        "Confidence-Based Abstention",
        fontsize=14
    )

    save_figure(
        fig,
        "figure7_abstention"
    )


def main():
    FIGURES_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    required_files = [
        "calibration_reliability_bins.csv",
        "calibration_metrics.csv",
        "risk_coverage_curves.csv",
        "aurc_summary.csv",
        "length_analysis.csv",
        "ece_sensitivity.csv",
        "bootstrap_comparisons.csv",
        "abstention_metrics.csv"
    ]

    for filename in required_files:
        path = RESULTS_DIR / filename

        if not path.exists():
            raise FileNotFoundError(path)

    print("All required result files found.")

    print("\nGenerating reliability diagrams...")
    plot_reliability()

    print("\nGenerating calibration metrics...")
    plot_calibration_metrics()

    print("\nGenerating risk-coverage curves...")
    plot_risk_coverage()

    print("\nGenerating input length figures...")
    plot_input_length()

    print("\nGenerating ECE sensitivity figures...")
    plot_ece_sensitivity()

    print("\nGenerating bootstrap intervals...")
    plot_bootstrap_intervals()

    print("\nGenerating abstention figures...")
    plot_abstention()

    pdf_files = list(
        FIGURES_DIR.glob("figure*.pdf")
    )

    png_files = list(
        FIGURES_DIR.glob("figure*.png")
    )

    assert len(pdf_files) == 7
    assert len(png_files) == 7

    print("\n" + "=" * 60)
    print("FIGURE GENERATION COMPLETED")
    print("=" * 60)

    print(f"PDF figures: {len(pdf_files)}")
    print(f"PNG figures: {len(png_files)}")
    print(f"Total figures: {len(pdf_files) + len(png_files)}")
    print(f"Saved to: {FIGURES_DIR}")


if __name__ == "__main__":
    main()
