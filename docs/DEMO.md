# One-minute demonstration

[Watch the silent, captioned walkthrough](demo.mp4), assembled from dashboard screenshots.

Start Streamlit using the [quick start](../README.md) and preload DistilBERT by analyzing the default review once. Return to Benchmark.

| Time | Action | Point to explain |
|---|---|---|
| 0–15 s | Select DistilBERT and IMDb at 95%. | Of 2,000 examples, the raw model accepts 1,806 with 139 errors. After temperature scaling, 561 are accepted with 3 errors. |
| 15–25 s | Hover over the reliability diagram and follow the risk–coverage curves. | Confidence closer to observed accuracy helps set a cutoff. At equal coverage the binary temperature and raw rankings coincide. |
| 25–35 s | Focus the threshold slider and use the right arrow to reach 100%. Lower it to 95%. | With no accepted reviews, accuracy is unavailable. The threshold changes workload while ECE stays fixed. |
| 35–45 s | Switch to RoBERTa. Scroll to the model comparison. | Raw IMDb accuracy reaches 90.05%, yet temperature ECE remains 5.43%. Accuracy and calibration answer different questions. |
| 45–60 s | Choose Live prediction, select DistilBERT, and analyze the original example below. | All methods predict positive. Only the uncalibrated confidence clears 95%. Ask whether a person should check it. |

> The first act dragged, but the ending won me over.

![Live prediction with raw and calibrated confidence and review recommendations](images/live.png)

[Benchmark screenshot](images/benchmark.png) · [390-pixel mobile layout](images/mobile.png)
