
from inputs import local_input
from registry import checkpoint, LABELS
import time
import sys
import random
import json

import numpy as np
import pandas as pd
import torch

from scipy.special import softmax
from tqdm import tqdm
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)

from config import (
    MODEL_NAME,
    MODEL_REVISION,
    SEED,
    BATCH_SIZE,
    MAX_LENGTH,
    DATA_DIR,
    RESULTS_DIR
)


def set_seed():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)


def load_model(model_id="distilbert"):
    spec = checkpoint(model_id)
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Using device: {device}", file=sys.stderr)

    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}", file=sys.stderr)

    source = local_input(model_id) or spec.repo
    tokenizer = AutoTokenizer.from_pretrained(
        source,
        revision=spec.revision
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        source,
        revision=spec.revision
    )

    model.to(device)
    model.eval()

    labels = {i: label.lower() for i, label in model.config.id2label.items()}
    if labels != dict(enumerate(LABELS)):
        raise ValueError("Expected negative at index 0 and positive at index 1")

    print("Model loaded successfully.", file=sys.stderr)
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}", file=sys.stderr)
    print(f"Model revision: {spec.revision}", file=sys.stderr)

    return tokenizer, model, device


def run_inference(df, tokenizer, model, device, name):
    original_index = df.index
    # Group similar lengths to reduce padding, then restore protocol order.
    df = df.sort_values("text", key=lambda texts: texts.str.len(), kind="stable")
    all_logits = []
    all_lengths = []

    if device.type == "cuda":
        torch.cuda.synchronize()

    start_time = time.perf_counter()

    for start in tqdm(
        range(0, len(df), BATCH_SIZE),
        desc=name,
        unit="batch"
    ):
        batch = df.iloc[start:start + BATCH_SIZE]
        texts = batch["text"].tolist()

        # Measure input lengths before truncation.
        full_tokens = tokenizer(
            texts,
            add_special_tokens=True,
            truncation=False,
            padding=False,
            verbose=False
        )

        lengths = [
            len(ids) for ids in full_tokens["input_ids"]
        ]

        all_lengths.extend(lengths)

        # Prepare inputs for model inference.
        inputs = tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=MAX_LENGTH,
            return_tensors="pt"
        )

        inputs = {
            key: value.to(device)
            for key, value in inputs.items()
        }

        # No gradients or training are required.
        with torch.inference_mode():
            outputs = model(**inputs)

        logits = outputs.logits.cpu().numpy()
        all_logits.append(logits)

    if device.type == "cuda":
        torch.cuda.synchronize()

    elapsed = time.perf_counter() - start_time

    logits = np.concatenate(
        all_logits,
        axis=0
    ).astype(np.float64)

    probabilities = softmax(logits, axis=1)

    predictions = np.argmax(probabilities, axis=1)
    confidence = np.max(probabilities, axis=1)

    assert logits.shape == (len(df), 2)
    assert np.isfinite(logits).all()
    assert np.isfinite(probabilities).all()
    assert np.allclose(probabilities.sum(axis=1), 1.0)

    result = df[
        ["example_id", "dataset", "partition", "label"]
    ].copy()

    result["logit_0"] = logits[:, 0]
    result["logit_1"] = logits[:, 1]

    result["prob_negative"] = probabilities[:, 0]
    result["prob_positive"] = probabilities[:, 1]

    result["prediction"] = predictions
    result["confidence"] = confidence

    result["correct"] = (
        result["prediction"] == result["label"]
    )

    result["token_length"] = all_lengths
    result["truncated"] = (
        result["token_length"] > MAX_LENGTH
    )

    print(f"\n{name} summary:")
    print(f"  Examples: {len(result)}")
    print(f"  Mean token length: {result['token_length'].mean():.2f}")
    print(f"  Maximum token length: {result['token_length'].max()}")
    print(f"  Truncated examples: {result['truncated'].sum()}")
    print(f"  Processing time: {elapsed:.2f} seconds")
    print(f"  Throughput: {len(result) / elapsed:.2f} examples/sec")

    metadata = {
        "partition": name,
        "examples": len(result),
        "elapsed_seconds": elapsed,
        "examples_per_second": len(result) / elapsed,
        "truncated_examples": int(result["truncated"].sum()),
        "mean_token_length": float(result["token_length"].mean())
    }

    return result.loc[original_index], metadata


def main():
    set_seed()

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    tokenizer, model, device = load_model()

    from splits import load_splits
    all_results = []
    all_metadata = []

    for name, df in load_splits(DATA_DIR).items():
        result, metadata = run_inference(
            df,
            tokenizer,
            model,
            device,
            name
        )

        result.to_csv(
            RESULTS_DIR / f"{name}_logits.csv",
            index=False
        )

        all_results.append(result)
        all_metadata.append(metadata)

    combined = pd.concat(
        all_results,
        ignore_index=True
    )

    assert len(combined) == 2872
    assert not combined.duplicated(
        ["dataset", "example_id"]
    ).any()

    combined.to_csv(
        RESULTS_DIR / "all_logits.csv",
        index=False
    )

    experiment_metadata = {
        "model": MODEL_NAME,
        "revision": MODEL_REVISION,
        "seed": SEED,
        "batch_size": BATCH_SIZE,
        "max_length": MAX_LENGTH,
        "device": str(device),
        "gpu": (
            torch.cuda.get_device_name(0)
            if device.type == "cuda"
            else None
        ),
        "pytorch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "total_examples": len(combined),
        "partitions": all_metadata
    }

    with open(
        RESULTS_DIR / "inference_metadata.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            experiment_metadata,
            file,
            indent=4
        )

    print("\n" + "=" * 50)
    print("INFERENCE COMPLETED SUCCESSFULLY")
    print("=" * 50)
    print(f"Total examples: {len(combined)}")
    print(f"Results saved to: {RESULTS_DIR}")


if __name__ == "__main__":
    main()
