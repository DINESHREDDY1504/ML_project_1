"""Batch headline and CSV classification page."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.app_state import get_model_bundle
from src.predictor import predict_batch

bundle = get_model_bundle()
selected_model = st.session_state.get("selected_model", bundle["best_model"])
sensitivity_shift = float(st.session_state.get("fake_sensitivity_shift", 0.0))

st.title("Batch headline analysis")
st.caption(
    f"Classify multiple headlines at once using **{selected_model}** "
    "by pasting lines of text or uploading a CSV file."
)

input_mode = st.segmented_control(
    "Input method",
    options=["Paste headlines", "Upload CSV"],
    default="Paste headlines",
    key="batch_input_mode",
)

headlines: list[str] = []
source_df: pd.DataFrame | None = None

if input_mode == "Paste headlines":
    raw_lines = st.text_area(
        "Headlines (one per line)",
        key="batch_text_area",
        height=180,
        placeholder=(
            "Celebrities Join Tax March in Protest of Donald Trump\n"
            "Did Miley Cyrus and Liam Hemsworth secretly get married?\n"
            "Federal Reserve announces quarterly interest rate decision"
        ),
    )
    if raw_lines.strip():
        headlines = [line.strip() for line in raw_lines.splitlines() if line.strip()]
else:
    uploaded_file = st.file_uploader(
        "Upload CSV file containing headlines",
        type=["csv"],
        key="batch_csv_uploader",
    )
    if uploaded_file is not None:
        try:
            source_df = pd.read_csv(uploaded_file)
        except Exception as exc:
            st.error(
                f"Could not read the uploaded CSV file: {exc}",
                title="CSV read error",
                icon=":material/error:",
            )
        else:
            if source_df.empty:
                st.warning(
                    "The uploaded CSV file contains no rows.",
                    title="Empty CSV",
                    icon=":material/warning:",
                )
            else:
                text_cols = [
                    col
                    for col in source_df.columns
                    if source_df[col].dtype == object or pd.api.types.is_string_dtype(source_df[col])
                ]
                candidate_cols = text_cols or list(source_df.columns)
                default_idx = candidate_cols.index("title") if "title" in candidate_cols else 0
                target_col = st.selectbox(
                    "Column containing headlines",
                    options=candidate_cols,
                    index=default_idx,
                    key="batch_csv_col",
                )
                headlines = source_df[target_col].fillna("").astype(str).tolist()

if not headlines:
    st.info(
        "Paste one or more headlines or upload a CSV file to generate batch predictions.",
        title="Waiting for input",
        icon=":material/info:",
    )
else:
    if len(headlines) > 5000:
        st.warning(
            f"Showing predictions for the first 5,000 of {len(headlines):,} rows to keep the browser responsive.",
            title="Row limit applied",
            icon=":material/warning:",
        )
        headlines = headlines[:5000]

    results_df = predict_batch(
        bundle,
        headlines,
        model_name=selected_model,
        fake_sensitivity_shift=sensitivity_shift,
    )

    total_count = len(results_df)
    fake_count = int((results_df["Prediction"] == "Fake").sum())
    real_count = int((results_df["Prediction"] == "Real").sum())
    valid_conf = results_df["Confidence"].dropna()
    avg_conf = float(valid_conf.mean()) if not valid_conf.empty else 0.0

    with st.grid(4):
        st.metric("Total headlines", f"{total_count:,}", border=True)
        st.metric(
            "Predicted real",
            f"{real_count:,}",
            delta=f"{real_count / total_count:.0%} of batch",
            delta_color="normal",
            border=True,
        )
        st.metric(
            "Predicted fake",
            f"{fake_count:,}",
            delta=f"{fake_count / total_count:.0%} of batch",
            delta_color="inverse" if fake_count > 0 else "off",
            border=True,
        )
        st.metric("Mean confidence", f"{avg_conf:.1%}", border=True)

    counts_df = pd.DataFrame(
        {
            "Prediction": ["Real", "Fake"],
            "Count": [real_count, fake_count],
        }
    )

    with st.container(border=True):
        st.markdown("#### Batch prediction breakdown")
        st.echarts_chart(
            {
                "dataset": {"source": counts_df},
                "tooltip": {"trigger": "axis"},
                "xAxis": {"type": "category"},
                "yAxis": {"type": "value", "minInterval": 1},
                "series": [{"type": "bar", "encode": {"x": "Prediction", "y": "Count"}}],
            },
            height=240,
            alt=f"Batch counts showing {real_count} real and {fake_count} fake predictions",
        )

    with st.container(horizontal=True, vertical_alignment="center", horizontal_alignment="distribute"):
        pred_filter = st.segmented_control(
            "Filter results",
            options=["All", "Fake", "Real"],
            default="All",
            key="batch_pred_filter",
        )
        csv_bytes = results_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download predictions CSV",
            data=csv_bytes,
            file_name="fake_news_predictions.csv",
            mime="text/csv",
            type="primary",
            icon=":material/download:",
            key="batch_download_btn",
        )

    filtered_df = (
        results_df
        if pred_filter in (None, "All")
        else results_df[results_df["Prediction"] == pred_filter]
    )

    st.dataframe(
        filtered_df,
        column_config={
            "Headline": st.column_config.TextColumn("Headline", width="large"),
            "Prediction": st.column_config.TextColumn("Prediction"),
            "Confidence": st.column_config.NumberColumn("Confidence", format="percent"),
            "Fake probability": st.column_config.NumberColumn("Fake probability", format="percent"),
            "Real probability": st.column_config.NumberColumn("Real probability", format="percent"),
        },
        hide_index=True,
        alt="Batch classification results with predicted labels and class probabilities",
    )
