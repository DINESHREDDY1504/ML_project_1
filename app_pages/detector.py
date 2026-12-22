"""Interactive single-headline fake news detector page."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.app_state import get_metrics_report, get_model_bundle
from src.predictor import predict_headline

bundle = get_model_bundle()
report = get_metrics_report()

selected_model = st.session_state.get("selected_model", bundle["best_model"])
sensitivity_shift = float(st.session_state.get("fake_sensitivity_shift", 0.0))
test_samples = report.get("test_samples", [])

st.session_state.setdefault("headline_input", "")
st.session_state.setdefault("last_analyzed_headline", "")
st.session_state.setdefault("analysis_history", [])
st.session_state.setdefault("compare_all_models", False)


def _apply_sample(sample_title: str) -> None:
    st.session_state["headline_input"] = sample_title
    st.session_state["last_analyzed_headline"] = sample_title


def _clear_input() -> None:
    st.session_state["headline_input"] = ""
    st.session_state["last_analyzed_headline"] = ""


st.title("Fake news headline detector")
st.caption(
    "Test any news headline using the trained TF-IDF + scikit-learn and XGBoost classifiers "
    "and inspect which terms influence the prediction."
)

if test_samples:
    with st.container(border=True):
        sample_labels = [
            f"[{s['source']} · {s['true_label']}] {s['title']}"
            for s in test_samples
        ]
        sample_col, btn_col = st.columns([4, 1], vertical_alignment="bottom")
        chosen_label = sample_col.selectbox(
            "Load a held-out test headline",
            options=sample_labels,
            key="sample_selector",
            help="Examples taken from the 20% test split (unseen during training).",
        )
        chosen_idx = sample_labels.index(chosen_label)
        btn_col.button(
            "Load sample",
            icon=":material/bolt:",
            key="load_sample_btn",
            width="stretch",
            on_click=_apply_sample,
            args=(test_samples[chosen_idx]["title"],),
        )

with st.container(border=True):
    headline_text = st.text_area(
        "News headline or article title",
        key="headline_input",
        placeholder="Enter a news headline, e.g., Scientists confirm drinking bleach cures all cancers overnight",
        height=100,
    )
    with st.container(horizontal=True, vertical_alignment="center"):
        analyze_clicked = st.button(
            "Analyze headline",
            type="primary",
            icon=":material/search:",
            key="analyze_btn",
        )
        st.button(
            "Clear",
            icon=":material/close:",
            key="clear_btn",
            on_click=_clear_input,
        )
        compare_all = st.toggle(
            "Compare all models",
            key="compare_all_models",
        )

if analyze_clicked and headline_text.strip():
    st.session_state["last_analyzed_headline"] = headline_text.strip()

active_headline = headline_text.strip() or st.session_state["last_analyzed_headline"]

if not active_headline:
    st.info(
        "Enter a headline above or load a held-out test sample to see the prediction, "
        "probability breakdown, and token-level signals.",
        title="Ready to analyze",
        icon=":material/info:",
    )
else:
    result = predict_headline(
        bundle,
        active_headline,
        model_name=selected_model,
        fake_sensitivity_shift=sensitivity_shift,
    )

    if not result["valid_input"]:
        st.warning(
            "No recognizable vocabulary tokens remained after removing URLs, punctuation, and stopwords. "
            "Try entering a fuller headline.",
            title="Insufficient text for classification",
            icon=":material/warning:",
        )
    else:
        history_entry = {
            "Headline": active_headline,
            "Model": selected_model,
            "Prediction": result["label_name"],
            "Confidence": result["confidence"],
        }
        history = st.session_state["analysis_history"]
        if not history or (
            history[0]["Headline"] != history_entry["Headline"]
            or history[0]["Model"] != history_entry["Model"]
            or history[0]["Prediction"] != history_entry["Prediction"]
        ):
            history.insert(0, history_entry)
            del history[15:]

        verdict_col, real_col, fake_col = st.columns([1.4, 1, 1])
        with verdict_col:
            with st.container(border=True, height="stretch"):
                if result["label_name"] == "Real":
                    st.success(
                        f"Predicted **Real** with {result['confidence']:.1%} confidence using **{selected_model}**.",
                        title="Likely real news headline",
                        icon=":material/check_circle:",
                    )
                else:
                    st.error(
                        f"Predicted **Fake** with {result['confidence']:.1%} confidence using **{selected_model}**.",
                        title="Likely fake news headline",
                        icon=":material/warning:",
                    )

        real_col.metric(
            "Real probability",
            f"{result['prob_real']:.1%}",
            delta=f"Cutoff: {result['real_threshold']:.0%}",
            delta_color="off",
            border=True,
            height="stretch",
        )
        fake_col.metric(
            "Fake probability",
            f"{result['prob_fake']:.1%}",
            delta="Elevated fake risk" if result["label_name"] == "Fake" else "Below fake cutoff",
            delta_color="inverse" if result["label_name"] == "Fake" else "off",
            border=True,
            height="stretch",
        )

        if result["matched_vocab_count"] <= 2:
            st.warning(
                f"Only {result['matched_vocab_count']} n-gram(s) matched the FakeNewsNet (2017–2018) vocabulary, "
                "so confidence is limited on newer or specialized phrasing.",
                title="Low vocabulary overlap",
                icon=":material/info:",
            )

        prob_df = pd.DataFrame(
            {
                "Class": ["Real", "Fake"],
                "Probability": [result["prob_real"], result["prob_fake"]],
            }
        )
        with st.container(border=True):
            st.markdown("#### Class probability breakdown")
            st.echarts_chart(
                {
                    "dataset": {"source": prob_df},
                    "tooltip": {"trigger": "axis", "valueFormatter": "percent"},
                    "grid": {"left": 70, "right": 30, "top": 20, "bottom": 30},
                    "xAxis": {
                        "type": "value",
                        "min": 0,
                        "max": 1,
                        "axisLabel": {"formatter": "percent"},
                    },
                    "yAxis": {"type": "category", "inverse": True},
                    "series": [
                        {
                            "type": "bar",
                            "encode": {"x": "Probability", "y": "Class"},
                            "label": {"show": True, "position": "right", "formatter": "percent"},
                        }
                    ],
                },
                height=140,
                alt=(
                    f"Probability bar chart showing {result['prob_real']:.0%} real "
                    f"and {result['prob_fake']:.0%} fake for the analyzed headline"
                ),
            )

        with st.container(border=True):
            st.markdown("#### Preprocessing & token signals")
            st.caption(
                f"Stemmed tokens ({len(result['tokens'])}): "
                + (", ".join(f"`{t}`" for t in result["tokens"]) if result["tokens"] else "None")
                + f" · Matched vocabulary n-grams: {result['matched_vocab_count']}"
            )

            signals = result["top_signals"]
            if signals:
                sig_df = pd.DataFrame(signals)
                st.dataframe(
                    sig_df,
                    column_config={
                        "term": st.column_config.TextColumn("Matched n-gram"),
                        "tfidf": st.column_config.NumberColumn("TF-IDF weight", format="%.4f"),
                        "impact": st.column_config.NumberColumn("Signal score", format="%.4f"),
                        "direction": st.column_config.TextColumn("Leans toward"),
                    },
                    hide_index=True,
                    alt="Top stemmed n-grams in the headline and their directional weights",
                )
            else:
                st.caption(
                    "None of the stemmed tokens in this headline matched the model's trained vocabulary."
                )

        if compare_all:
            with st.container(border=True):
                st.markdown(f"#### Comparison across all {len(bundle['models'])} models")
                rows = []
                for name in bundle["models"]:
                    res = predict_headline(
                        bundle,
                        active_headline,
                        model_name=name,
                        fake_sensitivity_shift=sensitivity_shift,
                    )
                    rows.append(
                        {
                            "Model": name,
                            "Prediction": res["label_name"],
                            "Confidence": res["confidence"],
                            "Fake probability": res["prob_fake"],
                            "Real probability": res["prob_real"],
                        }
                    )
                compare_df = pd.DataFrame(rows)
                st.dataframe(
                    compare_df,
                    column_config={
                        "Model": st.column_config.TextColumn("Model"),
                        "Prediction": st.column_config.TextColumn("Prediction"),
                        "Confidence": st.column_config.ProgressColumn(
                            "Confidence", min_value=0.0, max_value=1.0, format="%.1f%%"
                        ),
                        "Fake probability": st.column_config.NumberColumn(
                            "Fake probability", format="percent"
                        ),
                        "Real probability": st.column_config.NumberColumn(
                            "Real probability", format="percent"
                        ),
                    },
                    hide_index=True,
                    alt="Predictions and probabilities across all trained classifiers",
                )

if st.session_state["analysis_history"]:
    history_exp = st.expander(
        f"Recent session checks ({len(st.session_state['analysis_history'])})",
        on_change="rerun",
    )
    if history_exp.open:
        with history_exp:
            hist_df = pd.DataFrame(st.session_state["analysis_history"])
            st.dataframe(
                hist_df,
                column_config={
                    "Headline": st.column_config.TextColumn("Headline"),
                    "Model": st.column_config.TextColumn("Model"),
                    "Prediction": st.column_config.TextColumn("Prediction"),
                    "Confidence": st.column_config.NumberColumn("Confidence", format="percent"),
                },
                hide_index=True,
                alt="Recent headlines checked during this browser session",
            )
