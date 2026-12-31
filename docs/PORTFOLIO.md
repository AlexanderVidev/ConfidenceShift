# Portfolio drafts

Use after verifying personal contributions and clearing publication restrictions.

## Résumé

- Extended a sentiment calibration benchmark to compare DistilBERT, BERT and RoBERTa across 18 model, method and dataset combinations, with 2,000 paired bootstrap draws per evaluation set and reproducible split checks.
- Built a Streamlit dashboard and FastAPI inference service to quantify review workload. On 2,000 IMDb reviews, DistilBERT temperature scaling reduced calibration error from 8.89% to 3.55% while preserving 89.15% accuracy.

## LinkedIn

How much extra review work comes with a more cautious model? I explored that question in ConfidenceShift, an extension of my UT Austin sentiment calibration study. I compared three pretrained transformers on SST-2 and IMDb using raw probabilities, temperature scaling and Platt scaling.

At a 95% cutoff, temperature scaling reduced DistilBERT’s accepted mistakes from 139 to 3 on IMDb. It also sent 1,245 additional reviews to people. At equal coverage, the error count stayed the same. That distinction is why the dashboard shows both review volume and error rates alongside calibration metrics.

The project includes a Streamlit demo, a FastAPI service, Docker packaging and reproducible statistical checks. I used AI-assisted development and review for the extension.
