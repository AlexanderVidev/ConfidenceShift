"""Measure local HTTP handler latency and verify model-cache reuse."""
import csv
import sys
from time import perf_counter

import numpy as np
from fastapi.testclient import TestClient

from api import app
from prediction import _load
from registry import MODELS


def measure(client, model, requests=20):
    body = {"model_id": model, "text": "The final scene was worth the wait.", "threshold": .95}
    _load.cache_clear()
    timings = []
    for i in range(requests + 1):
        start = perf_counter()
        response = client.post("/predict", json=body)
        timings.append((perf_counter() - start) * 1000)
        response.raise_for_status()
        if i == 0:
            expected = response.json()
        elif response.json() != expected:
            raise ValueError("Inconsistent predictions")
    if _load.cache_info().misses != 1 or _load.cache_info().hits != requests:
        raise ValueError("Expected one load and a cache hit per warm request")
    return [model, requests, round(timings[0], 2),
            *np.percentile(timings[1:], [50, 95]).round(2)]


if __name__ == "__main__":
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(["model_id", "warm_requests", "first_ms", "median_ms", "p95_ms"])
    with TestClient(app) as client:
        for name in MODELS:
            out.writerow(measure(client, name))
