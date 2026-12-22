"""Streamlit entrypoint for the Fake News Detector application."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.app_state import get_metrics_report, get_model_bundle  # noqa: E402

SENSITIVITY_SHIFTS = {
    "Strict": -0.08,
    "Balanced": 0.0,
    "Sensitive": 0.08,
}

st.set_page_config(
    layout="wide",
    page_icon=":material/verified_user:",
)

try:
    bundle = get_model_bundle()
    report = get_metrics_report()
except FileNotFoundError as exc:
    st.error(str(exc), title="Missing trained model artifacts", icon=":material/error:")
    st.stop()

model_names = list(bundle["models"].keys())
best_model = bundle["best_model"]

st.session_state.setdefault("selected_model", best_model)
if st.session_state["selected_model"] not in model_names:
    st.session_state["selected_model"] = best_model
st.session_state.setdefault("sensitivity_mode", "Balanced")

with st.sidebar:
    st.markdown("### Detector settings")
    selected_model = st.selectbox(
        "Classification model",
        options=model_names,
        key="selected_model",
        help="Switch between scikit-learn classifiers and the CPU XGBoost model. Complement Naive Bayes and Logistic Regression lead Macro F1.",
    )
    sensitivity_mode = st.segmented_control(
        "Fake-news sensitivity",
        options=["Strict", "Balanced", "Sensitive"],
        key="sensitivity_mode",
        help="Sensitive flags more borderline headlines as Fake; Strict reduces false alarms.",
    )
    if sensitivity_mode not in SENSITIVITY_SHIFTS:
        st.session_state["sensitivity_mode"] = "Balanced"
        sensitivity_mode = "Balanced"
    st.session_state["fake_sensitivity_shift"] = SENSITIVITY_SHIFTS[sensitivity_mode]

    active_metrics = report["models"].get(selected_model)
    if active_metrics:
        with st.container(border=True):
            st.caption(f"Active model: **{selected_model}**")
            col_a, col_b = st.columns(2)
            col_a.metric("Accuracy", f"{active_metrics['accuracy']:.1%}")
            col_b.metric("Fake recall", f"{active_metrics['recall_fake']:.1%}")
            if active_metrics.get("split_method"):
                st.caption(f"Eval split: {active_metrics['split_method']}")

    st.caption(
        "Trained on FakeNewsNet titles (GossipCop & PolitiFact, 2017–2018) with balanced priors. "
        "Predictions reflect headline patterns, not external fact-checking."
    )

page = st.navigation(
    [
        st.Page(
            "app_pages/detector.py",
            title="Headline detector",
            icon=":material/fact_check:",
            default=True,
        ),
        st.Page(
            "app_pages/batch_analysis.py",
            title="Batch analysis",
            icon=":material/upload_file:",
        ),
        st.Page(
            "app_pages/model_insights.py",
            title="Model & dataset insights",
            icon=":material/analytics:",
        ),
    ]
)

page.run()
