# ConfidenceShift

## Sentiment calibration under distribution shift

On 2,000 IMDb reviews, temperature scaling reduced DistilBERT’s expected calibration error from **8.89% to 3.55%** while preserving **89.15% accuracy**. At a 95% confidence cutoff, the model accepted 561 reviews instead of 1,806. That left 1,245 more reviews for a person to check.

ConfidenceShift compares DistilBERT, BERT and RoBERTa on short SST-2 sentences and longer IMDb reviews. It fits two calibrators on 436 separate SST-2 examples and evaluates 18 combinations of checkpoint, method and dataset. A Streamlit dashboard shows how calibration changes the queue for human review. A FastAPI service applies the same decision rule to new reviews.

[Results](artifacts/report/comparison.csv) · [Confidence intervals](artifacts/report/intervals.csv) · [60-second demo](docs/demo.mp4) · [Walkthrough](docs/DEMO.md) · [REST API](docs/API.md) · [Reproduction](docs/REPRODUCE.md) · [Release review](docs/RELEASE.md)

![ConfidenceShift benchmark showing the same 2,000 IMDb reviews at a 95% cutoff](docs/images/benchmark.png)

## Run locally

Run these commands from the repository root with Python 3.12. In Windows PowerShell, replace the activation command with `.\.venv\Scripts\Activate.ps1`. The benchmark opens without downloading models or raw reviews.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-app.txt
python -m unittest discover -s src
python src/verify_release.py
streamlit run src/dashboard.py
```

For live inference on Linux x86-64, stop Streamlit, install the CPU dependencies and restart it. Run the API in another terminal with the same environment active.

```bash
python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu -c constraints-linux.txt -r requirements-service.txt
streamlit run src/dashboard.py
# In a second terminal
python -m uvicorn api:app --app-dir src --port 8090 --no-access-log
```

Open [Streamlit](http://localhost:8501) or [interactive API documentation](http://localhost:8090/docs). First use can download 256–479 MiB per model. The [deployment guide](docs/API.md) covers Docker and model caching.

The verifier recomputes 18 comparisons, 48 paired confidence intervals and 21,924 risk–coverage rows from the included model scores. [Reproduction notes](docs/REPRODUCE.md) cover fresh inference and the original experiment.

## Findings

Each row below uses the same examples across all three calibration methods. ECE is the average absolute gap between confidence and accuracy across 15 equal-width bins weighted by bin size. Lower is better.

| Dataset | Checkpoint | Accuracy, raw and temperature | Platt accuracy | Raw ECE | Temperature ECE | Platt ECE |
|---|---|---:|---:|---:|---:|---:|
| SST-2 | DistilBERT | 92.43% | 92.20% | 6.56% | 3.74% | 3.67% |
| SST-2 | BERT | 92.89% | 93.12% | 5.45% | 2.10% | 1.98% |
| SST-2 | RoBERTa | 94.27% | 94.27% | 3.93% | 3.03% | 1.47% |
| IMDb | DistilBERT | 89.15% | 88.85% | 8.89% | 3.55% | 2.55% |
| IMDb | BERT | 88.80% | 88.90% | 8.12% | 2.95% | 2.90% |
| IMDb | RoBERTa | 90.05% | 90.05% | 6.77% | 5.43% | 4.37% |

**IMDb workload at 95%.** Each cell gives mistakes among accepted predictions. The rest of the 2,000 reviews go to a person.

| Checkpoint | Raw | Temperature | Platt | Temperature ECE change in percentage points, 95% CI |
|---|---:|---:|---:|---:|
| DistilBERT | 139 / 1,806 | 3 / 561 | 8 / 604 | −5.34 [−6.28, −3.70] |
| BERT | 123 / 1,705 | 34 / 1,021 | 24 / 1,058 | −5.17 [−5.64, −4.37] |
| RoBERTa | 92 / 1,745 | 1 / 404 | 5 / 503 | −1.34 [−2.03, −0.63] |

**Why compare at equal coverage?** DistilBERT made 136 fewer errors among accepted reviews at the 95% cutoff, but it also accepted far fewer reviews. At a fixed 1,600 accepted reviews, raw and temperature scaling made the same number of mistakes for each model (80, 100 and 65 respectively). A positive temperature rescales binary margins and preserves their ordering by magnitude. Platt scaling adds an intercept and can flip decisions.

**Observed CPU performance.** During IMDb inference DistilBERT processed 2.69 reviews/s, BERT 1.07 and RoBERTa 1.39. The tokenizers truncated 262, 262 and 232 reviews respectively. These are single runs on shared hardware. [Performance and uncertainty notes](docs/REPRODUCE.md) explain the limits.

## Architecture

```mermaid
flowchart LR
  D[Pinned SST-2 and IMDb] --> V[Check IDs, labels and overlap]
  R[Model registry] --> I[Transformer inference]
  V --> I
  I -->|436 SST-2 calibration rows| F[Fit temperature and Platt]
  I -->|Held-out scores| E[Evaluate 18 combinations]
  F --> E
  E --> A[Versioned scores and reports]
  A --> B[Streamlit benchmark]
  F --> M[Calibration manifests]
  M --> P[Shared prediction function]
  R --> C[One cached checkpoint per worker]
  C --> P
  P --> U[Streamlit live view]
  P --> H[FastAPI]
```

The [frozen protocol](protocol/) separates calibration from 436 SST-2 and 2,000 IMDb evaluation examples. Training histories and checkpoint selection differ. All comparison intervals are within checkpoint. The sample cannot isolate the effect of review length or architecture.

## Project history

Aleksandar Videv developed the [original DistilBERT study](docs/BASELINE.md) for UT Austin CS 388. Subsequent extensions include the reusable CSV audit, multi-checkpoint evaluation, dashboard, API and release checks. See the [original implementation plan](docs/IMPLEMENTATION_PLAN.md) and [release notes](docs/RELEASE.md) for scope, attribution and publication limits.
