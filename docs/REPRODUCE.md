# Reproduce ConfidenceShift

## Offline checks

Start at the repository root with Python 3.12. On Linux x86-64, use the captured constraints for the release environment.

```bash
python -m pip install -c constraints-linux.txt -r requirements-app.txt
export PYTHONPATH=src OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
python -m unittest discover -s src
python -m unittest discover -s integration
python src/verify_release.py
python src/benchmark.py
python src/audit.py results/sst2_calibration_logits.csv results/imdb_evaluation_logits.csv --threshold 0.95
```

The verifier checks the release hashes, validates IDs and labels, refits each calibrator, checks the frozen parameters and reconstructs the comparison, 48 paired intervals, 21,924 risk–coverage rows and summary in a temporary directory. The benchmark command replays only the historical DistilBERT cache in a new results/runs directory. Run `python run.py --plots` to regenerate the original study’s metric, threshold and bootstrap tables under `results/` and seven charts under `figures/`. The legacy `run.py --fresh` overwrites the original cache.

## Full CPU run

Allow several GB of disk space. Review the dataset and model terms first. The following path stages only the pinned test and validation parquet files, tokenizers and weights. Keep data/ out of Git.

```bash
python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu -c constraints-linux.txt -r requirements-service.txt -r requirements-inference.txt
export PYTHONPATH=src OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export CONFIDENCE_INPUTS="$PWD/data/pinned"
python src/inputs.py "$CONFIDENCE_INPUTS"
export HF_HUB_OFFLINE=1
python src/comparison.py results/new-comparison
REAL_WEIGHTS=1 python -m unittest discover -s integration
python src/performance.py
```

The [file checksums](../protocol/inputs.sha256) cover all 19 inputs. The original release run staged the same files under local Hub snapshots and loaded the two parquet files directly. The helper now supports this workflow without external setup. Leave CONFIDENCE_INPUTS and HF_HUB_OFFLINE unset to use the standard Hub download path. The API and dashboard need only the relevant checkpoint files for live use.

The comparison runs DistilBERT first and stops on changed predicted labels. Only continue after investigating any deviation. To reuse three completed fresh run directories, append `--runs DISTILBERT_DIR BERT_DIR ROBERTA_DIR` in that order. A comparison requires a new output directory. Retain all three run directories. Each holds a manifest, metrics and three score files. For a replacement release, run `python src/artifacts.py MODEL_ID RUN_DIR` per model in a scratch branch, replace artifacts/report with the corresponding comparison output and run the verifier. Restart both applications. Keep raw text and weights out of the repository.

## Evaluation protocol

- Seed 42. The SST-2 validation split was divided into disjoint, stratified groups of 436 for calibration and 436 for evaluation. IMDb uses 1,000 positive and 1,000 negative rows from test. Membership, labels and order match the [original cache](../protocol/cache.json). The original data revisions were unrecorded. Fresh dataset commits are pinned in [config](../src/config.py).
- Checks include dataset-scoped IDs and normalized text overlap between calibration and evaluation. One IMDb review occurs under two test IDs, 17191 and 17210. The original sample was retained, with 1,999 distinct normalized texts. Row intervals treat examples as independent. Neither checks for exact overlap nor the model cards rule out pretraining exposure, fine-tuning contamination or validation-based model selection.
- Every model uses its own pinned tokenizer, negative class 0, positive class 1, float32 inference, a 512-token limit, batch size 16 and length grouping. Frozen score rows return to the original order. DistilBERT matched all 2,872 original decisions. Maximum absolute confidence drift was below 0.000009. See [baseline deltas](../artifacts/report/baseline.json).
- Fit one positive temperature by minimizing calibration log loss and a separate unregularized logistic regression on the positive minus negative logit for Platt scaling. Both use only calibration labels. Raw probabilities use softmax. Accuracy and macro F1 measure decisions. NLL uses natural logs, Brier is mean squared positive-class probability error, and ECE uses maximum class confidence in 15 equal-width bins. Each bin includes its lower endpoint, with 1 included in the last bin.
- The table gives two-sided 95% Wilson intervals for accuracy. Paired percentile intervals use 2,000 replacement draws of evaluation rows with identical indices across methods, recomputing bins each draw. Deltas are calibrated minus raw, recorded as fractions. Intervals condition on the fitted calibrators and omit training uncertainty. Sparse bins can make ECE unstable. No multiple-testing correction or between-model significance test is applied. The historical report used a different resampling order.
- The at95 columns accept confidence ≥ 0.95. The top80 columns keep floor(0.8 × N), ordering by decreasing confidence then numeric ID. Risk is mistakes divided by accepted count. It is undefined with no accepted rows. [Curves](../artifacts/report/risk_coverage.csv) include all nonempty prefixes. Thresholds were fixed before evaluation.
- [Comparison](../artifacts/report/comparison.csv) throughput includes both length measurement and batched tokenization, inference and device transfer. It excludes model loading, fitting and scoring. Each model ran once per split, so the three method rows share timing. The host had a two-core CPU quota on an Intel Xeon Platinum 8573C, 8 GiB memory and no CUDA GPU. Background workloads differed. These measurements cannot establish relative architecture speed.
- [Latency](latency.csv) measures the local FastAPI test client with a fixed short sentence. The first request includes loading staged weights and, for the first model, library imports. Twenty serial warm requests per model check identical responses and cache hits. Medians and p95 exclude network and model downloads. These are smoke measurements under shared load.

## Data and model sources

The [registry](../src/registry.py) and [configuration](../src/config.py) pin the [DistilBERT](https://huggingface.co/distilbert/distilbert-base-uncased-finetuned-sst-2-english), [BERT](https://huggingface.co/doyoungkim/bert-base-uncased-finetuned-sst2) and [RoBERTa](https://huggingface.co/JeremiahZ/roberta-base-sst2) checkpoints. The repository includes scores, IDs and labels derived from [SST-2](https://huggingface.co/datasets/stanfordnlp/sst2) and [IMDb](https://huggingface.co/datasets/stanfordnlp/imdb). Raw reviews and weights download separately. Check the source terms and course publication rules before redistributing derived files.
