"""Run with streamlit run src/dashboard.py."""
import altair as alt
import pandas as pd
import streamlit as st

from artifacts import manifest_for, scores_for
from benchmark import probabilities
from calibration import get_labels, get_logits
from comparison import workload
from metrics import calibration_bins, evaluate_probabilities
from prediction import MAX_CHARS, predict

NAMES = {"distilbert": "DistilBERT", "bert": "BERT", "roberta": "RoBERTa"}
SETS = {"IMDb": "imdb_evaluation", "SST-2": "sst2_evaluation"}
METHODS = {"raw": "Raw", "temperature": "Temperature", "platt": "Platt"}
COLORS = ["#566b8e", "#00856b", "#c06123"]
ERRORS = (ValueError, OSError, KeyError, TypeError, ImportError, RuntimeError)


@st.cache_data(show_spinner=False)
def study(model, dataset):
    manifest, frames = scores_for(model)
    split = SETS[dataset]
    frame = frames[split]
    labels = get_labels(frame)
    scores = probabilities(get_logits(frame), manifest["parameters"])
    timing = next(t for t in manifest["partitions"] if t["partition"] == split)
    metrics, bins, curves = [], [], []
    for key, probs in scores.items():
        method = METHODS[key]
        metrics.append({"Model": NAMES[model], "Method": method,
                        **evaluate_probabilities(labels, probs),
                        "Throughput": timing["examples_per_second"],
                        "Truncated": timing["truncated_examples"]})
        bins.append(calibration_bins(labels, probs).query("count > 0").assign(Method=method))
        _, curve = workload(frame.example_id.to_numpy(), labels, probs)
        curves.append(curve.assign(Method=method))
    return metrics, pd.concat(bins), pd.concat(curves), scores, labels


def charts(bins, curves):
    color = alt.Color("Method:N", scale=alt.Scale(domain=list(METHODS.values()), range=COLORS),
                      legend=alt.Legend(orient="bottom", title=None))
    left, right = st.columns(2)
    with left.container(border=True):
        st.subheader("Reliability")
        st.caption("Points on the diagonal match observed accuracy. Hover for bin counts.")
        axis = alt.Axis(format=".0%")
        domain = alt.Scale(domain=[.45, 1], nice=False)
        points = alt.Chart(bins).mark_line(point=True, strokeWidth=2).encode(
            x=alt.X("confidence:Q", title="Mean confidence", axis=axis, scale=domain),
            y=alt.Y("accuracy:Q", title="Accuracy", axis=axis, scale=alt.Scale(domain=[0, 1])),
            color=color, tooltip=["Method", "count", alt.Tooltip("confidence", format=".2%"),
                                  alt.Tooltip("accuracy", format=".2%")])
        line = alt.Chart(pd.DataFrame({"x": [.45, 1]})).mark_line(
            strokeDash=[4, 4], color="#9aa6a6").encode(x="x:Q", y="x:Q")
        st.altair_chart((line + points).properties(height=260), width="stretch")
    with right.container(border=True):
        st.subheader("Risk vs. coverage")
        st.caption("Move right to accept more reviews. Lower curves mean fewer errors among accepted reviews.")
        plot = alt.Chart(curves).mark_line(strokeWidth=2).encode(
            x=alt.X("coverage:Q", title="Share accepted", axis=axis),
            y=alt.Y("risk:Q", title="Error rate", axis=axis), color=color,
            strokeDash=alt.StrokeDash("Method:N", legend=None, sort=list(METHODS.values())),
            tooltip=["Method", "accepted", "mistakes", alt.Tooltip("risk", format=".2%")])
        st.altair_chart(plot.properties(height=260), width="stretch")
    st.caption("Raw and temperature rankings overlap. Equal confidence is ordered by example ID.")
    with st.expander("Inspect reliability bins"):
        st.dataframe(bins, hide_index=True)


def benchmark(model, dataset, threshold):
    metrics, bins, curves, scores, labels = study(model, dataset)
    for col, row, color in zip(st.columns(3), metrics, COLORS):
        method = row["Method"]
        key = next(k for k, v in METHODS.items() if v == method)
        p = scores[key]
        accept = p.max(1) >= threshold
        n = int(accept.sum())
        errors = int((p.argmax(1)[accept] != labels[accept]).sum())
        accuracy = f"{1-errors/n:.2%}" if n else "Unavailable"
        with col.container(border=True):
            st.markdown(f'<b style="color:{color}">● &nbsp;{method}</b>', unsafe_allow_html=True)
            st.metric("Calibration error", f"{row['ece']:.2%}")
            st.markdown(f"**{n:,} accepted** · {n/len(labels):.1%} coverage")
            st.progress(n/len(labels))
            st.write(f"{errors:,} mistakes · {len(labels)-n:,} for review")
            st.caption(f"Accepted accuracy  ·  {accuracy}")
    st.caption("Expected calibration error (ECE) averages the absolute gap between confidence and accuracy across 15 bins, weighted by bin size.")
    charts(bins, curves)
    st.subheader(f"Model comparison · {dataset}")
    st.caption("Full evaluation set. CPU throughput includes tokenization and excludes model loading.")
    rows = list(metrics)
    for other in NAMES:
        if other != model:
            try:
                rows.extend(study(other, dataset)[0])
            except ERRORS:
                st.warning(f"{NAMES[other]} results unavailable")
    df = pd.DataFrame(rows).rename(columns={"accuracy": "Accuracy", "ece": "ECE",
        "macro_f1": "Macro F1", "nll": "NLL", "brier": "Brier", "Throughput": "Reviews/s"})
    df = df[["Model", "Method", "Accuracy", "ECE", "Macro F1", "NLL", "Brier", "Reviews/s", "Truncated"]]
    shown = df.copy()
    for key in ("Accuracy", "ECE"):
        shown[key] = shown[key].map("{:.2%}".format)
    st.dataframe(shown.round(4), hide_index=True, width="stretch")
    st.download_button("Download comparison", df.to_csv(index=False), f"{dataset}.csv")


def clear_prediction():
    st.session_state.pop("prediction", None)


def live(model, threshold):
    st.subheader("Try a movie review")
    text = st.text_area("Review", "The first act dragged, but the ending won me over.",
                        max_chars=MAX_CHARS, on_change=clear_prediction)
    st.caption("Use a non-sensitive example. The selected checkpoint loads on first use.")
    if st.button("Analyze sentiment", type="primary"):
        clear_prediction()
        if not text.strip():
            st.warning("Enter a review first.")
            return
        with st.spinner("Scoring review…"):
            response = predict(text, model, threshold, manifest=manifest_for(model))
        st.session_state.prediction = response
    response = st.session_state.get("prediction")
    if not response or response["model_id"] != model:
        return
    st.caption("Last submitted prediction · change the threshold to update recommendations.")
    if response["truncated"]:
        st.warning("The model used only the first 512 tokens, including special tokens.")
    for col, (key, result) in zip(st.columns(3), response["results"].items()):
        with col.container(border=True):
            st.subheader(METHODS[key])
            st.metric(result["label"].title(), f"{result['confidence']:.2%}")
            st.write(f"Positive probability · {result['positive_probability']:.2%}")
            if result["label"] != response["results"]["raw"]["label"]:
                st.warning("Label changed after calibration")
            if result["confidence"] < threshold:
                st.warning("Send for human review")
            else:
                st.success("Accept prediction")
    st.caption("Confidence is an estimate. Measuring accuracy requires labeled examples.")


def main():
    st.set_page_config(page_title="ConfidenceShift", layout="wide")
    st.markdown("""<style>
    .block-container{max-width:1240px;padding:3.6rem 2rem}
    [data-testid=stVerticalBlockBorderWrapper], [data-testid=stLayoutWrapper]:has(>div>div[data-testid=stVerticalBlock]){border-radius:16px}
    [data-testid=stVerticalBlock][style*="border:"]{background:white}
    h1{letter-spacing:-1.7px;font-size:2.5rem!important}
    h3{font-size:1.14rem!important}
    </style>""", unsafe_allow_html=True)
    st.markdown("**:green[◩ &nbsp; CONFIDENCESHIFT]** &nbsp; / &nbsp; Sentiment calibration", unsafe_allow_html=True)
    view = st.radio("Workspace", ["Benchmark", "Live prediction"],
                                horizontal=True, label_visibility="collapsed")
    offline = view != "Live prediction"
    st.title("How many reviews need a second look?" if offline else "Live sentiment analysis")
    cols = st.columns([1, 1, 2] if offline else [1, 2])
    model = cols[0].selectbox("Checkpoint", list(NAMES), format_func=NAMES.get, on_change=clear_prediction)
    if offline:
        dataset = cols[1].selectbox("Evaluation set", list(SETS))
    threshold = cols[-1].slider("Accept at or above", 50, 100, 95, format="%d%%") / 100
    try:
        if offline:
            benchmark(model, dataset, threshold)
        else:
            live(model, threshold)
    except ERRORS:
        st.error("Results or model weights unavailable. Check the release files and model cache.")


if __name__ == "__main__":
    main()
