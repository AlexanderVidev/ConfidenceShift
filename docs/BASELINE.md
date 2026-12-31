# ConfidenceShift

**How much trust should a sentiment classifier earn when the reviews get longer?**

On 2,000 IMDb reviews, DistilBERT averaged 97.70% confidence and got 89.15% right. Fitting one temperature on a separate set of short SST-2 examples brought mean confidence down to 89.13%. All 2,000 predicted labels stayed the same.

![Calibration error and scoring metrics by dataset and method](../comparison.png)

## What changed?

Expected calibration error (ECE) measures the weighted gap between confidence and accuracy across 15 equal-width bins. Lower is better.

| Evaluation set | Raw ECE | Temperature ECE | Platt ECE | Accuracy before and after temperature scaling |
| --- | ---: | ---: | ---: | ---: |
| SST-2 (436) | 6.56% | 3.74% | 3.67% | 92.43% |
| IMDb (2,000) | 8.89% | 3.55% | 2.55% | 89.15% |

**Which method would I choose?** Temperature scaling preserves decisions and confidence ordering for this binary model. Platt scaling achieved the lowest IMDb ECE, but it changed 12 decisions and accuracy fell to 88.85%. Temperature scaling also had the better IMDb log loss and Brier score.

**What happens at a 95% confidence cutoff?** Raw scores accepted 1,806 IMDb reviews with 139 mistakes. Temperature scaling accepted 561 with 3 mistakes. That leaves 1,439 for review. A team with limited review capacity should compare methods at equal coverage before setting a cutoff.

[Metrics](../results/calibration_metrics.csv) · [Thresholds](../results/abstention_metrics.csv) · [Paired bootstrap intervals](../results/bootstrap_comparisons.csv)

## Run a confidence audit

Use Python 3.10 or 3.11 in a virtual environment. The included scores let you run this on a CPU without downloading model weights or review text.

~~~sh
python -m pip install -r requirements.txt
python src/audit.py results/sst2_calibration_logits.csv results/imdb_evaluation_logits.csv --threshold 0.95
~~~

To evaluate another binary classifier, replace the two CSV paths with separate calibration and evaluation files. Both need unique example_id values, a binary label and two raw scores named logit_0 and logit_1. The optional dataset column scopes IDs. Use consistent IDs across splits so the overlap check works. The JSON output includes accuracy, calibration error, log loss, Brier score, coverage, review counts and accuracy on accepted examples.

## Reproduce the study

~~~sh
python -m unittest discover -s src
python run.py --plots
~~~

The runner fits both calibrators, evaluates abstention, checks input length and truncation, runs 2,000 paired bootstrap replicates per evaluation set and writes seven charts to figures/. Omit --plots for tables only.

To regenerate the cached scores, install requirements-inference.txt and run python run.py --fresh --plots. This downloads the datasets and model and overwrites the three score files. The [configuration](../src/config.py) pins the model revision, seed and 512-token limit.

## Study design and limits

I used a [DistilBERT checkpoint fine-tuned on SST-2](https://huggingface.co/distilbert/distilbert-base-uncased-finetuned-sst-2-english). I split the [SST-2](https://huggingface.co/datasets/stanfordnlp/sst2) validation set into 436 calibration examples and 436 held-out examples. The balanced [IMDb](https://huggingface.co/datasets/stanfordnlp/imdb) test sample was used only for evaluation.

The 95% paired bootstrap interval for the change in IMDb ECE with temperature scaling was −6.25 to −3.69 percentage points. On SST-2 the interval crossed zero. These estimates are conditional on the fitted calibrators and this sample. Both datasets concern movies, and longer reviews can be truncated, so the experiment cannot isolate the effect of length or establish performance in unrelated domains.

Developed by Aleksandar Videv for UT Austin CS 388, then extended with a reusable CSV audit and regression tests.
