"""Shared dashboard and API boundary. Importing this module needs no weights."""
from functools import lru_cache
from threading import Lock
import math


from benchmark import probabilities, protocol
from config import MAX_LENGTH
from registry import LABELS, checkpoint


def validate_manifest(manifest, model_id):
    expected = protocol(model_id)
    if not isinstance(manifest, dict) or any(manifest.get(k) != v for k, v in expected.items()):
        raise ValueError("Incompatible benchmark manifest")
    params = manifest.get("parameters")
    run = manifest.get("run_id")
    if (not isinstance(run, str) or not run.strip() or not isinstance(params, dict)
            or set(params) != {"temperature", "slope", "intercept"}
            or any(type(v) not in (int, float) or not math.isfinite(v) for v in params.values())
            or params["temperature"] <= 0):
        raise ValueError("Invalid run ID or calibration parameters")


MAX_CHARS = 10000
_inference_lock = Lock()


@lru_cache(maxsize=1)
def _load(model_id):
    try:
        from inference import load_model
        return load_model(model_id)
    except Exception as exc:
        # Tokenizer and weight readers have different native exception types.
        raise RuntimeError("Checkpoint could not be loaded") from exc


def _infer(text, model_id):
    import torch
    tokenizer, model, device = _load(model_id)
    length = len(tokenizer(text, truncation=False, verbose=False)["input_ids"])
    inputs = tokenizer(text, truncation=True, max_length=MAX_LENGTH, return_tensors="pt")
    with torch.inference_mode():
        logits = model(**inputs.to(device)).logits.cpu().double().numpy()
    return logits, length > MAX_LENGTH


def predict(text, model_id, threshold, *, manifest):
    spec = checkpoint(model_id)
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Expected nonempty text")
    if len(text) > MAX_CHARS:
        raise ValueError("Review exceeds 10000 characters")
    if type(threshold) not in (float, int) or not 0.5 <= threshold <= 1:
        raise ValueError("Threshold must be between 0.5 and 1")
    validate_manifest(manifest, model_id)
    with _inference_lock:
        logits, truncated = _infer(text, model_id)
    results = {}
    for method, probs in probabilities(logits, manifest["parameters"]).items():
        confidence = float(probs.max())
        results[method] = dict(label=LABELS[int(probs.argmax())],
                               positive_probability=float(probs[0, 1]),
                               confidence=confidence, review=confidence < threshold)
    return dict(run_id=manifest["run_id"], model_id=model_id, revision=spec.revision,
                truncated=truncated, results=results)
