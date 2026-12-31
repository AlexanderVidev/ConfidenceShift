
from datasets import load_dataset, Dataset
from inputs import local_input
from sklearn.model_selection import train_test_split
from collections import Counter
import numpy as np
import pandas as pd

from config import (
    SST2_DATASET, DATASET_REVISIONS,
    IMDB_DATASET,
    SEED,
    CALIBRATION_SIZE,
    SST2_TEST_SIZE,
    IMDB_TEST_SIZE,
    DATA_DIR
)


def prepare_sst2():
    path = local_input("sst2.parquet")
    if path:
        dataset = Dataset.from_parquet(path)
    else:
        dataset = load_dataset(SST2_DATASET, revision=DATASET_REVISIONS[SST2_DATASET], split="validation")

    indices = np.arange(len(dataset))
    labels = np.array(dataset["label"])

    cal_indices, eval_indices = train_test_split(
        indices,
        train_size=CALIBRATION_SIZE,
        test_size=SST2_TEST_SIZE,
        random_state=SEED,
        stratify=labels
    )

    assert len(cal_indices) == CALIBRATION_SIZE
    assert len(eval_indices) == SST2_TEST_SIZE
    assert len(set(cal_indices) & set(eval_indices)) == 0

    calibration = pd.DataFrame({
        "example_id": [dataset[int(i)]["idx"] for i in cal_indices],
        "dataset": "SST-2",
        "partition": "calibration",
        "text": [dataset[int(i)]["sentence"] for i in cal_indices],
        "label": labels[cal_indices]
    })

    evaluation = pd.DataFrame({
        "example_id": [dataset[int(i)]["idx"] for i in eval_indices],
        "dataset": "SST-2",
        "partition": "evaluation",
        "text": [dataset[int(i)]["sentence"] for i in eval_indices],
        "label": labels[eval_indices]
    })

    return calibration, evaluation


def prepare_imdb():
    path = local_input("imdb.parquet")
    if path:
        dataset = Dataset.from_parquet(path)
    else:
        dataset = load_dataset(IMDB_DATASET, revision=DATASET_REVISIONS[IMDB_DATASET], split="test")

    labels = np.array(dataset["label"])

    negative_indices = np.where(labels == 0)[0]
    positive_indices = np.where(labels == 1)[0]

    rng = np.random.default_rng(SEED)

    selected_negative = rng.choice(
        negative_indices,
        size=IMDB_TEST_SIZE // 2,
        replace=False
    )

    selected_positive = rng.choice(
        positive_indices,
        size=IMDB_TEST_SIZE // 2,
        replace=False
    )

    selected_indices = np.concatenate([
        selected_negative,
        selected_positive
    ])

    rng.shuffle(selected_indices)

    assert len(selected_indices) == IMDB_TEST_SIZE
    assert len(set(selected_indices)) == IMDB_TEST_SIZE

    evaluation = pd.DataFrame({
        "example_id": selected_indices,
        "dataset": "IMDb",
        "partition": "evaluation",
        "text": [dataset[int(i)]["text"] for i in selected_indices],
        "label": labels[selected_indices]
    })

    return evaluation


def validate_splits(calibration, sst2_eval, imdb_eval):
    assert len(calibration) == CALIBRATION_SIZE
    assert len(sst2_eval) == SST2_TEST_SIZE
    assert len(imdb_eval) == IMDB_TEST_SIZE

    assert calibration["example_id"].is_unique
    assert sst2_eval["example_id"].is_unique
    assert imdb_eval["example_id"].is_unique

    assert not (
        set(calibration["example_id"])
        & set(sst2_eval["example_id"])
    )

    assert Counter(calibration["label"]) == {0: 214, 1: 222}
    assert Counter(sst2_eval["label"]) == {0: 214, 1: 222}

    assert Counter(imdb_eval["label"]) == {
        0: IMDB_TEST_SIZE // 2,
        1: IMDB_TEST_SIZE // 2
    }

    for df in [calibration, sst2_eval, imdb_eval]:
        assert not df.isnull().any().any()
        assert set(df["label"].unique()) == {0, 1}
        assert df["text"].str.strip().ne("").all()

    print("\nDataset validation passed.")


def print_summary(name, df):
    counts = Counter(df["label"])

    print(f"\n{name}:")
    print(f"  Total: {len(df)}")
    print(f"  Negative: {counts[0]}")
    print(f"  Positive: {counts[1]}")


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    print("Preparing SST-2...")
    calibration, sst2_eval = prepare_sst2()

    print("Preparing IMDb...")
    imdb_eval = prepare_imdb()

    validate_splits(calibration, sst2_eval, imdb_eval)

    calibration.to_csv(
        DATA_DIR / "sst2_calibration.csv",
        index=False,
        encoding="utf-8"
    )

    sst2_eval.to_csv(
        DATA_DIR / "sst2_evaluation.csv",
        index=False,
        encoding="utf-8"
    )

    imdb_eval.to_csv(
        DATA_DIR / "imdb_evaluation.csv",
        index=False,
        encoding="utf-8"
    )

    print_summary("SST-2 calibration", calibration)
    print_summary("SST-2 evaluation", sst2_eval)
    print_summary("IMDb evaluation", imdb_eval)

    total = len(calibration) + len(sst2_eval) + len(imdb_eval)

    print(f"\nTotal examples: {total}")
    print("Overlapping SST-2 IDs: 0")
    print(f"Dataset files saved to: {DATA_DIR}")


if __name__ == "__main__":
    main()
