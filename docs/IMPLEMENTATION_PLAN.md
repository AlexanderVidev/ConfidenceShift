# ConfidenceShift implementation handoff

**Goal** — Let a reviewer reproduce a sentiment calibration benchmark, enter a review, and understand when a model's confidence warrants human review.

[Baseline at fa3a2eb](https://github.com/AlexanderVidev/ConfidenceShift/tree/fa3a2ebf59350e08262b7bde6b7a8aa1521f7df7) · [Run instructions](../README.md)

Each phase below is an assignable work order. Estimates are focused engineering days for one person, excluding download and compute waits. Owners are roles to assign. Use Codex for implementation and testing, and ChatGPT for protocol review and final interpretation.

## Working agreement

- Branch from current main for each work order. Keep the original scores unchanged. Store new results under a separate run ID. Never commit model weights, raw reviews, secrets or local paths.
- In every pull request include the commands run, test output, changed results, limitations and reproduction steps. Request review from the next phase owner. Merge with a merge commit, verify main, and share the commit link.
- Keep the private repository and release visibility unchanged until the project owner approves publication. Use a separate reviewer for statistical claims.

## Phase 1 — Baseline | Complete for cached replay

**Owner** — Project lead. Five tests passed and seven figures were regenerated from saved scores. Fresh inference is outstanding.

From a clean checkout, install requirements.txt, run `python -m unittest discover -s src` and `python run.py --plots`. Check that the 436 calibration IDs are disjoint from the 436 SST-2 evaluation IDs. IMDb has 2,000 evaluation examples. Confirm that temperature scaling changes zero IMDb decisions and reduces 15-bin ECE from 8.89% to 3.55% at 89.15% accuracy. Stop and investigate any discrepancy before comparing models.

## Phase 2 — Multi-model benchmark | ML engineer | 3–5 days

**Branch** — feat/model-benchmark. Start with Phase 1. Review src/config.py, load_data.py, inference.py, calibration.py and statistical_analysis.py.

### 2A. Freeze the protocol

1. Record the existing split IDs, labels, dataset revisions where available, seed and file checksums. Validate fresh dataset alignment before running inference. Preserve existing run.py and audit.py commands.
2. Add a registry for DistilBERT, BERT and RoBERTa. Select binary sentiment checkpoints with documented training provenance, compatible labels, licenses and immutable revisions. Verify the positive label explicitly. Exclude checkpoints trained on evaluation examples. If training histories differ or are uncertain, document them and limit conclusions to the checkpoints.
3. Define the shared artifact contract below. Commit a small synthetic fixture so UI and API work can start independently.

### 2B. Run and evaluate

1. Add a model selector and isolated output directory. Repeat DistilBERT inference first. Compare predictions and scores against the cache, documenting numerical differences and investigating label changes. Save environment, device, runtime and truncation counts.
2. Run all eligible models on identical IDs. Fit temperature and Platt parameters separately for each checkpoint using only the calibration partition. Freeze them before evaluation. Never select thresholds on IMDb.
3. Report accuracy, macro F1, 15-bin ECE, NLL, Brier score, changed decisions and risk versus coverage. Compare the 95% confidence cutoff and matched 80% coverage with a documented tie rule. Use 2,000 paired resamples per evaluation set for within-model differences and report 95% intervals.
4. Deliver a single comparison table, reproducible command, machine-readable artifacts and a short interpretation. Explain why monotonic temperature scaling can alter workload at fixed confidence while preserving binary ranking.

**Acceptance** — Three verified checkpoints yield 18 evaluation rows across two sets and three methods. Tests reject missing or duplicated IDs, misaligned labels, split leakage and incompatible artifacts. If a checkpoint cannot be verified, flag the missing row group and agree on a replacement before claiming completion. No improvement target is required.

## Shared contract | ML and backend owners

- Version each run with a manifest containing model ID, revision, tokenizer, label mapping, max length, split checksums, seed, software versions and fitted parameters. Key metrics by run, dataset, model and method. Store probabilities as numbers from 0 to 1.
- Implement a shared Python prediction function used by both interfaces. Accept text, an allowlisted model ID and a threshold from 0.5 through 1. Return run ID, model revision, truncation flag and one result per method with label, positive probability, confidence and review flag. Review when confidence is strictly below threshold. Platt may change the label.
- Before parallel work, agree on one JSON fixture for a normal response and one for invalid input. The ML owner implements inference, the UI owner consumes the contract, and the backend owner validates requests and serializes results.

## Phase 3 — Interactive demo | Frontend engineer | 2–3 days

**Branch** — feat/dashboard. Start with the Phase 2A fixture. Finish against real Phase 2B artifacts.

1. Build a Streamlit app with two views. Benchmark loads saved results without downloading models. Live prediction loads the selected checkpoint on demand and reuses it across requests.
2. Benchmark offers model and dataset selectors, calibration curves with bin counts, risk–coverage plots and a threshold slider. Display coverage, mistakes among accepted examples and review count. Explain ECE in one sentence.
3. Live prediction accepts a typed review or original example. Show raw, temperature and Platt predictions side by side. Highlight changed labels, review decisions and truncation. A single review has no measured accuracy without a ground-truth label.
4. Handle blank input, missing artifacts, unavailable models and zero accepted examples. Show undefined accuracy as unavailable. Keep submitted text out of logs and persistent storage.

**Acceptance** — At 95% on the cached IMDb baseline, raw predictions accept 1,806 reviews with 139 mistakes. Temperature accepts 561 with 3 mistakes. Verify threshold equality, keyboard operation, narrow screens and a real prediction against the shared function. Include screenshots and launch instructions.

## Phase 4 — API, packaging and CI | Backend engineer | 2–3 days

**Branch** — feat/inference-service. Start contract tests after 2A. Integrate with Phase 3 after both implementations pass.

1. Expose GET /health, GET /models and POST /predict with FastAPI and typed schemas. Document sample requests, response units, allowed models, input length limit, errors and readiness. Reject blank text, unknown models and invalid thresholds. Avoid logging review text.
2. Load each requested checkpoint once per worker and validate its parameters against the manifest. Bound model caching for laptop memory. Report unavailable weights clearly. Keep offline benchmark mode functional.
3. Provide a CPU Docker build, pinned dependencies, mounted model cache and a documented local startup command. Separate network-dependent inference tests from lightweight tests.
4. Configure GitHub Actions for unit tests, fixture-based API and UI checks, cached regression tests and container build. Document a manual smoke test with real weights.

**Acceptance** — Clean build starts locally. API and UI match labels and review decisions on the same fixture and real input, with probabilities within 0.00001 on the same runtime. Invalid inputs yield documented 4xx responses. Test missing weights and a second request without reloading. Supply CI evidence.

## Phase 5 — Release review | Project lead and independent reviewer | 1–2 days

**Branch** — docs/portfolio-release. Requires Phases 2–4.

1. Reproduce the quick start from a clean checkout. Verify cached replay, fresh inference evidence, dashboard, API and Docker. Record commands, tested hardware, runtime and known limitations.
2. Reconcile the README, figures and benchmark CSV. Check sample counts, denominator, relative versus absolute changes, confidence intervals, truncation and possible training overlap. Distinguish pretrained checkpoint evaluation from model training.
3. Add a concise architecture diagram, screenshots, a 60-second demo walkthrough and links to the original study where approved. Document contributions by owner and separate course work from later extensions.
4. Review course publication rules and redistribution terms before any public release. Prepare release notes, two résumé bullets and a LinkedIn summary based on verified results and individual contributions.

**Acceptance** — A second person can reproduce the headline metric and explain the workload tradeoff. All links work for the intended audience. Record the final main commit and any unresolved issues. Public release is a separate owner decision.

## Schedule and scope

With three contributors, start Phase 2A together. Then run 2B, 3 and 4 in parallel against the frozen contract. Reserve an integration day before Phase 5. Budget 8–13 person-days plus integration. For solo work, follow numerical order. Defer cloud hosting, user accounts, additional datasets and custom model training until the core demo passes.
