# Sentiment API

Start from the [installation instructions](../README.md). FastAPI serves [Swagger UI](http://localhost:8090/docs), [ReDoc](http://localhost:8090/redoc) and [OpenAPI JSON](http://localhost:8090/openapi.json). The API and Streamlit use the same [prediction function](../src/prediction.py) in separate processes.

| Request | Result |
|---|---|
| GET /health | HTTP 200 with status ok or degraded and count of valid manifests. Checks process liveness and calibration metadata. |
| GET /models | Registered model IDs, immutable revisions and manifest availability. No weights are loaded. |
| POST /predict | A single movie review evaluated with raw, temperature and Platt scores. The first request also checks model availability. |

```bash
curl -fsS http://localhost:8090/predict \
  -H 'Content-Type: application/json' \
  -d '{"model_id":"distilbert","text":"The ending won me over.","threshold":0.95}'
```

- Required fields are a nonblank text string of at most 10,000 characters and a model ID from `distilbert`, `bert` or `roberta`. Unknown fields are rejected. Threshold is an optional JSON number in [0.5, 1], default 0.95.
- The response identifies the model, revision and calibration run. `truncated` means tokenization exceeded 512 tokens including special tokens. Each entry in `results` gives a label, positive probability, confidence (the larger class probability) and a review flag. Ties choose negative. A review is recommended strictly below the threshold, using unrounded probabilities.
- See the [synthetic request and response](../protocol/prediction.json). HTTP 422 indicates invalid input. HTTP 503 indicates unavailable calibration data or model loading failure. Both use an `error` string. Avoid retry loops on persistent 503s. Check the manifest, cache permissions and network access.
- The first request loads the checkpoint. A worker retains one model, serializes inference and evicts on switching. The disk cache persists across restarts. Restart after updating artifacts. Use a live request to verify readiness for a selected model.
- Designed for trusted local use. No authentication, rate limiting or TLS is included. Set request body limits, access controls, timeouts and transport security before any external deployment. Disable proxy body logging. The application does not persist reviews.

## CPU container

Use Docker BuildKit on Linux x86-64. The image includes the API, packaged scores and calibration manifests. Run the dashboard and full replay from the checkout.

```bash
docker build -t confidenceshift .
docker run --rm -p 127.0.0.1:8090:8090 -v confidence-cache:/home/app/cache confidenceshift
```

The process runs as UID 10001. Use a new named volume or ensure a bind mount permits that user to read and write. For pre-staged inputs from [reproduction](REPRODUCE.md), mount the verified directory read-only at /inputs and set CONFIDENCE_INPUTS=/inputs and HF_HUB_OFFLINE=1. In environments with a custom certificate authority, build with `--secret id=ca,src=/path/to/ca-bundle.pem`. The secret is available to pip only during the install step.
