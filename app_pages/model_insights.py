"""Model evaluation metrics and FakeNewsNet dataset insights page."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.app_state import get_metrics_report

report = get_metrics_report()
models_dict = report["models"]
best_model = report["best_model"]
dataset_summary = report["dataset_summary"]
top_terms = report["top_terms"]

selected_model = st.session_state.get("selected_model", best_model)
if selected_model not in models_dict:
    selected_model = best_model

st.title("Model & dataset insights")
st.caption(
    "Evaluation results on held-out FakeNewsNet test splits (80/20 stratified for "
    "scikit-learn baselines; 5-fold StratifiedGroupKFold fold 1 for XGBoost) "
    "and linguistic signals learned by the classifiers."
)

best_vals = models_dict[best_model]
st.info(
    f"**{best_model}** leads on Macro F1 ({best_vals['macro_f1']:.1%}) with "
    f"{best_vals['accuracy']:.1%} accuracy and {best_vals['roc_auc']:.3f} ROC-AUC.",
    title="Top performing model on imbalanced test split",
    icon=":material/trophy:",
)

comparison_rows = []
for name, vals in models_dict.items():
    comparison_rows.append(
        {
            "Model": name,
            "Accuracy": vals["accuracy"],
            "Macro F1": vals["macro_f1"],
            "ROC-AUC": vals["roc_auc"],
            "Fake recall": vals["recall_fake"],
            "PolitiFact Fake recall": vals.get("politifact_recall_fake", vals["recall_fake"]),
            "Fake F1": vals["f1_fake"],
            "Real F1": vals["f1_real"],
            "Train time (s)": vals["train_time_sec"],
        }
    )
comparison_df = pd.DataFrame(comparison_rows)

with st.container(border=True):
    st.markdown("#### Classifier benchmark on held-out test set")
    st.dataframe(
        comparison_df,
        column_config={
            "Model": st.column_config.TextColumn("Model"),
            "Accuracy": st.column_config.NumberColumn("Accuracy", format="percent"),
            "Macro F1": st.column_config.NumberColumn("Macro F1", format="percent"),
            "ROC-AUC": st.column_config.NumberColumn("ROC-AUC", format="%.4f"),
            "Fake recall": st.column_config.NumberColumn("Fake recall", format="percent"),
            "PolitiFact Fake recall": st.column_config.NumberColumn(
                "PolitiFact Fake recall", format="percent"
            ),
            "Fake F1": st.column_config.NumberColumn("Fake F1", format="percent"),
            "Real F1": st.column_config.NumberColumn("Real F1", format="percent"),
            "Train time (s)": st.column_config.NumberColumn("Train time (s)", format="%.2f"),
        },
        hide_index=True,
        alt="Comparison table of Accuracy, Macro F1, ROC-AUC, Fake recall, and per-class F1 across all classifiers",
    )

    chart_df = comparison_df[["Model", "Accuracy", "Macro F1", "Fake recall", "PolitiFact Fake recall"]]
    st.echarts_chart(
        {
            "legend": {},
            "tooltip": {"trigger": "axis", "valueFormatter": "percent"},
            "dataset": {"source": chart_df},
            "xAxis": {"type": "category"},
            "yAxis": {"type": "value", "min": 0, "max": 1, "axisLabel": {"formatter": "percent"}},
            "series": [
                {"type": "bar", "name": "Accuracy", "encode": {"x": "Model", "y": "Accuracy"}},
                {"type": "bar", "name": "Macro F1", "encode": {"x": "Model", "y": "Macro F1"}},
                {"type": "bar", "name": "Fake recall", "encode": {"x": "Model", "y": "Fake recall"}},
                {
                    "type": "bar",
                    "name": "PolitiFact Fake recall",
                    "encode": {"x": "Model", "y": "PolitiFact Fake recall"},
                },
            ],
        },
        height=300,
        alt="Grouped bar chart comparing Accuracy, Macro F1, Fake recall, and PolitiFact Fake recall across all models",
    )

    st.caption(
        "Note: Baseline scikit-learn models were evaluated on a stratified 80/20 split, while "
        "XGBoost was evaluated on a 5-fold StratifiedGroupKFold split (fold 1, zero normalized-headline overlap)."
    )

st.markdown(f"#### Confusion matrix & class metrics: {selected_model}")
active_vals = models_dict[selected_model]
cm = active_vals["confusion_matrix"]
# cm layout: [[TN (actual Fake, pred Fake), FP (actual Fake, pred Real)],
#             [FN (actual Real, pred Fake), TP (actual Real, pred Real)]]
cm_table = pd.DataFrame(
    {
        "Actual class": ["Actual Fake (0)", "Actual Real (1)"],
        "Predicted Fake (0)": [cm[0][0], cm[1][0]],
        "Predicted Real (1)": [cm[0][1], cm[1][1]],
    }
)

left_cm, right_metrics = st.columns([1.1, 1])
with left_cm:
    with st.container(border=True, height="stretch"):
        st.markdown("**Confusion matrix (test set)**")
        st.dataframe(
            cm_table,
            column_config={
                "Actual class": st.column_config.TextColumn("Actual class"),
                "Predicted Fake (0)": st.column_config.NumberColumn("Predicted Fake", format="%,d"),
                "Predicted Real (1)": st.column_config.NumberColumn("Predicted Real", format="%,d"),
            },
            hide_index=True,
            alt=f"Confusion matrix for {selected_model} on the test split",
        )
        st.caption(
            f"True Fake: {cm[0][0]:,} · False Real: {cm[0][1]:,} · "
            f"False Fake: {cm[1][0]:,} · True Real: {cm[1][1]:,}"
        )

with right_metrics:
    with st.container(border=True, height="stretch"):
        st.markdown("**Per-class precision, recall & F1**")
        per_class_df = pd.DataFrame(
            {
                "Class": ["Fake (0)", "Real (1)"],
                "Precision": [active_vals["precision_fake"], active_vals["precision_real"]],
                "Recall": [active_vals["recall_fake"], active_vals["recall_real"]],
                "F1 score": [active_vals["f1_fake"], active_vals["f1_real"]],
            }
        )
        st.dataframe(
            per_class_df,
            column_config={
                "Class": st.column_config.TextColumn("Class"),
                "Precision": st.column_config.NumberColumn("Precision", format="percent"),
                "Recall": st.column_config.NumberColumn("Recall", format="percent"),
                "F1 score": st.column_config.NumberColumn("F1 score", format="percent"),
            },
            hide_index=True,
            alt=f"Precision, recall, and F1 scores by class for {selected_model}",
        )

st.markdown("#### Strongest headline n-gram signals (Logistic Regression)")
fake_terms_df = pd.DataFrame(top_terms["fake_indicators"]).assign(
    abs_weight=lambda d: d["weight"].abs()
)
real_terms_df = pd.DataFrame(top_terms["real_indicators"])

term_col_fake, term_col_real = st.columns(2)
with term_col_fake:
    with st.container(border=True, height="stretch"):
        st.markdown("**Top Fake-leaning n-grams**")
        st.echarts_chart(
            {
                "dataset": {"source": fake_terms_df},
                "tooltip": {"trigger": "axis"},
                "grid": {"left": 110, "right": 24, "top": 12, "bottom": 28},
                "xAxis": {"type": "value"},
                "yAxis": {"type": "category", "inverse": True},
                "series": [
                    {
                        "type": "bar",
                        "encode": {"x": "abs_weight", "y": "term"},
                    }
                ],
            },
            height=60 + 22 * len(fake_terms_df),
            alt="Horizontal bar chart of the 15 n-grams most strongly associated with fake news titles",
        )

with term_col_real:
    with st.container(border=True, height="stretch"):
        st.markdown("**Top Real-leaning n-grams**")
        st.echarts_chart(
            {
                "dataset": {"source": real_terms_df},
                "tooltip": {"trigger": "axis"},
                "grid": {"left": 110, "right": 24, "top": 12, "bottom": 28},
                "xAxis": {"type": "value"},
                "yAxis": {"type": "category", "inverse": True},
                "series": [
                    {
                        "type": "bar",
                        "encode": {"x": "weight", "y": "term"},
                    }
                ],
            },
            height=60 + 22 * len(real_terms_df),
            alt="Horizontal bar chart of the 15 n-grams most strongly associated with real news titles",
        )

st.markdown("#### FakeNewsNet dataset overview")
with st.grid(4):
    st.metric("Cleaned records", f"{dataset_summary['total_records']:,}", border=True)
    st.metric(
        "Real headlines",
        f"{dataset_summary['real_count']:,}",
        delta=f"{dataset_summary['real_count'] / dataset_summary['total_records']:.1%}",
        delta_color="off",
        border=True,
    )
    st.metric(
        "Fake headlines",
        f"{dataset_summary['fake_count']:,}",
        delta=f"{dataset_summary['fake_count'] / dataset_summary['total_records']:.1%}",
        delta_color="off",
        border=True,
    )
    st.metric("Avg words / headline", f"{dataset_summary['avg_word_count']}", border=True)

source_df = pd.DataFrame(dataset_summary["source_breakdown"])
with st.container(border=True):
    st.markdown("**Records by source and label**")
    st.echarts_chart(
        {
            "legend": {},
            "tooltip": {"trigger": "axis"},
            "dataset": {"source": source_df},
            "xAxis": {"type": "category"},
            "yAxis": {"type": "value"},
            "series": [
                {"type": "bar", "name": "Real", "encode": {"x": "source", "y": "real"}},
                {"type": "bar", "name": "Fake", "encode": {"x": "source", "y": "fake"}},
            ],
        },
        height=260,
        alt="Bar chart showing GossipCop has far more records than PolitiFact, with real news outnumbering fake news",
    )
    st.caption(
        "Scope & limitations: FakeNewsNet is heavily weighted toward entertainment headlines (GossipCop) "
        "and has a ~3:1 real-to-fake class imbalance. Predictions reflect statistical patterns in headline wording "
        "rather than external fact verification."
    )
