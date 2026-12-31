# Release review

## Changes and ownership

Aleksandar Videv developed the original DistilBERT calibration study for UT Austin CS 388. The baseline remains in results/ and [the historical write-up](BASELINE.md). The CSV audit and subsequent extensions are separate from that original submission. The current extension used Codex for engineering, verification and independent agent reviews. It evaluates third-party checkpoints and fits lightweight calibrators. It does not train transformer backbones.

The release adds a model registry, pinned data and artifact checks, comparative CPU results, Streamlit, FastAPI, a CPU container and GitHub Actions. [Verification](REPRODUCE.md) and [demo steps](DEMO.md) cover the complete workflow.

## Review findings

- A separate code-review agent identified missing score hashes, stale UI results after edits, native checkpoint failures, version drift and an overly short live-test timeout. Changes added score verification against original metrics, hashes on new runs, frozen-parameter evaluation, UI resets, safer load errors, degraded readiness tests and a longer live timeout. Restart workers after artifact changes.
- A separate statistical reviewer recomputed all 18 combinations from logits with an independent sigmoid and weighted-count bootstrap implementation. Accuracy intervals, all 48 paired intervals, workload counts and timing arithmetic agreed within numerical tolerance. The reviewer found a duplicate evaluation text and clarified how resampling order changes the historical interval. See [methods and limitations](REPRODUCE.md).
- The code and statistics reviews were performed by independent AI agents. Human sign-off remains a publication decision. No approval from UT Austin, upstream publishers or a human statistician is implied.

## Publication gate

Keep the existing repository visibility. Do not distribute course deliverables, raw datasets, weights or restricted material without appropriate permission. This release contains logits and dataset-derived IDs and labels, so a separate redistribution check still applies.

| Item | Review status |
|---|---|
| Course materials | The applicable CS 388 syllabus and assignment publication terms were not supplied. Obtain instructor confirmation before public sharing. |
| Datasets | Check the [SST-2](https://huggingface.co/datasets/stanfordnlp/sst2) and [IMDb](https://huggingface.co/datasets/stanfordnlp/imdb) source terms and citation requirements for derived outputs. No raw reviews bundled. |
| Checkpoints | Cards list Apache 2.0 for [DistilBERT](https://huggingface.co/distilbert/distilbert-base-uncased-finetuned-sst-2-english) and [BERT](https://huggingface.co/doyoungkim/bert-base-uncased-finetuned-sst2), MIT for [RoBERTa](https://huggingface.co/JeremiahZ/roberta-base-sst2). No weights bundled. Recheck terms at the [pinned revisions](../src/registry.py) before redistribution. |
| Repository and infrastructure | Decide the code license and attribution, review dependencies and any public demo for privacy and security, run hosted CI and obtain owner approval before changing visibility or releasing an image. |

The imported snapshot was supplied as a ZIP identified by its authoring session as local commit 1a7e7c1. The archive omitted Git history. See [GitHub Actions](https://github.com/AlexanderVidev/ConfidenceShift/actions) for hosted checks. The local verification below describes the original development environment.

## Local verification

- A clean clone of candidate de6e4cd used the prepared Python 3.12 environment. The 13 unit tests, five offline integration tests, artifact replay, cached benchmark, CSV audit and historical plot pipeline passed. The latter generated seven PNG and seven PDF files. Only the original study uses the legacy runner.
- The full six-test integration suite with staged real weights passed on the development checkout. The shared prediction logic and API agreed across three models within 0.00001 and reused the selected checkpoint. [Latency checks](latency.csv) repeated 20 requests per checkpoint.
- Chromium verified the 95% workload example, keyboard movement to 100%, the unavailable accuracy state, live prediction and a 390 px viewport without horizontal overflow. The [demo](demo.mp4) uses captured screens.
- Clean release replay uses saved scores. Fresh inference was completed once per checkpoint on this host. An independent second full weight run and testing on other hardware remain outside this evidence.
- The CPU Docker build started Uvicorn as UID 10001 in the build container and passed HTTP checks for health, all three manifests, OpenAPI and a blank request. This host's Docker VFS driver exhausted the disk when creating an additional standalone container. The separate docker run and port mapping check is configured in CI and remains unverified here. The local test image and build cache were cleared to restore the development environment.
