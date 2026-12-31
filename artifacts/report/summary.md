# Calibration results

On IMDb, temperature scaling produced the following changes.

| Checkpoint | Raw ECE | Scaled ECE | Raw accepted at 95% | Scaled accepted at 95% | Changed labels |
|---|---:|---:|---:|---:|---:|
| distilbert | 8.89% | 3.55% | 1806 | 561 | 0 |
| bert | 8.12% | 2.95% | 1705 | 1021 | 0 |
| roberta | 6.77% | 5.43% | 1745 | 404 | 0 |

A positive temperature divides every binary logit margin by the same
constant. This preserves the sign and ranking by absolute margin.
Confidence can still cross 95%, changing review volume. Compare top80_risk
in comparison.csv to hold the accepted count fixed. Platt scaling also fits
an intercept and can change decisions. These findings apply to the pinned
checkpoints. Their training and validation histories may differ.
