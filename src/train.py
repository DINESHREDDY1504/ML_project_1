"""Training and evaluation pipeline for the Fake News Detector."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import cross_val_predict, train_test_split
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocess import extract_source, preprocess_title  # noqa: E402

DATA_PATH = PROJECT_ROOT / "data" / "clean_data" / "fakenewsnet_cleaned.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "fake_news_models.joblib"
METRICS_PATH = PROJECT_ROOT / "reports" / "model_metrics.json"

POLITIFACT_SAMPLE_WEIGHT = 5.0


def _build_models() -> dict[str, tuple[Any, bool]]:
    """Return mapping of model name to (estimator, tune_threshold_via_cv)."""
    return {
        "Logistic Regression": (
            LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                alpha=1 / 1.5,
                fit_intercept=False,
                random_state=42,
            ),
            False,
        ),
        "Complement Naive Bayes": (
            ComplementNB(alpha=0.5),
            False,
        ),
        "Random Forest": (
            RandomForestClassifier(
                n_estimators=150,
                max_depth=40,
                min_samples_leaf=2,
                class_weight="balanced_subsample",
                n_jobs=-1,
                random_state=42,
            ),
            True,
        ),
        "Decision Tree": (
            DecisionTreeClassifier(
                max_depth=35,
                min_samples_leaf=2,
                class_weight="balanced",
                random_state=42,
            ),
            True,
        ),
    }


def _tune_real_threshold(
    pipeline: Pipeline,
    x_train: pd.Series,
    y_train: pd.Series,
    sample_weight: np.ndarray,
) -> float:
    """Find the Real-class probability cutoff that maximizes Macro F1 via 3-fold CV."""
    oof_real_probs = cross_val_predict(
        pipeline,
        x_train,
        y_train,
        cv=3,
        method="predict_proba",
        params={"clf__sample_weight": sample_weight},
    )[:, 1]

    best_threshold = 0.5
    best_macro_f1 = -1.0
    for candidate in np.linspace(0.35, 0.70, 36):
        preds = (oof_real_probs >= candidate).astype(int)
        score = float(f1_score(y_train, preds, average="macro"))
        if score > best_macro_f1:
            best_macro_f1 = score
            best_threshold = float(candidate)
    return round(best_threshold, 3)


def _evaluate_model(
    pipeline: Pipeline,
    x_test: pd.Series,
    y_test: pd.Series,
    sources_test: pd.Series,
    real_threshold: float,
    train_seconds: float,
) -> dict[str, Any]:
    y_prob = pipeline.predict_proba(x_test)[:, 1]
    y_pred = (y_prob >= real_threshold).astype(int)
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])

    pf_mask = sources_test == "PolitiFact"
    gc_mask = sources_test == "GossipCop"

    return {
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_test, y_pred, average="macro")), 4),
        "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
        "precision_fake": round(float(precision_score(y_test, y_pred, pos_label=0)), 4),
        "recall_fake": round(float(recall_score(y_test, y_pred, pos_label=0)), 4),
        "f1_fake": round(float(f1_score(y_test, y_pred, pos_label=0)), 4),
        "precision_real": round(float(precision_score(y_test, y_pred, pos_label=1)), 4),
        "recall_real": round(float(recall_score(y_test, y_pred, pos_label=1)), 4),
        "f1_real": round(float(f1_score(y_test, y_pred, pos_label=1)), 4),
        "politifact_accuracy": round(float(accuracy_score(y_test[pf_mask], y_pred[pf_mask])), 4),
        "politifact_recall_fake": round(
            float(recall_score(y_test[pf_mask], y_pred[pf_mask], pos_label=0)), 4
        ),
        "gossipcop_accuracy": round(float(accuracy_score(y_test[gc_mask], y_pred[gc_mask])), 4),
        "gossipcop_recall_fake": round(
            float(recall_score(y_test[gc_mask], y_pred[gc_mask], pos_label=0)), 4
        ),
        "real_threshold": real_threshold,
        "confusion_matrix": cm.tolist(),
        "train_time_sec": round(train_seconds, 2),
    }


def _extract_top_terms(pipeline: Pipeline, top_k: int = 15) -> dict[str, list[dict[str, float | str]]]:
    vectorizer: TfidfVectorizer = pipeline.named_steps["tfidf"]
    clf: LogisticRegression = pipeline.named_steps["clf"]
    feature_names = vectorizer.get_feature_names_out()
    coefs = clf.coef_[0]

    fake_idx = np.argsort(coefs)[:top_k]
    real_idx = np.argsort(coefs)[-top_k:][::-1]

    return {
        "fake_indicators": [
            {"term": str(feature_names[i]), "weight": round(float(coefs[i]), 4)}
            for i in fake_idx
        ],
        "real_indicators": [
            {"term": str(feature_names[i]), "weight": round(float(coefs[i]), 4)}
            for i in real_idx
        ],
    }


def _build_test_samples(df_test: pd.DataFrame) -> list[dict[str, Any]]:
    samples: list[dict[str, Any]] = []
    for source in ("PolitiFact", "GossipCop"):
        for label_val, label_name in ((0, "Fake"), (1, "Real")):
            subset = df_test[
                (df_test["source"] == source)
                & (df_test["label"] == label_val)
                & (df_test["title"].str.len().between(30, 120))
            ]
            for row in subset.head(3).itertuples():
                samples.append(
                    {
                        "title": str(row.title),
                        "true_label": label_name,
                        "source": source,
                    }
                )
    return samples


def train_and_save(
    data_path: Path = DATA_PATH,
    model_path: Path = MODEL_PATH,
    metrics_path: Path = METRICS_PATH,
) -> dict[str, Any]:
    """Train classifiers on FakeNewsNet titles and persist artifacts + metrics."""
    df = pd.read_csv(data_path, usecols=["id", "news_url", "title", "label"])
    df["title"] = df["title"].fillna("").astype(str)
    df["source"] = df["id"].apply(extract_source)
    df["processed_title"] = df["title"].apply(preprocess_title)
    df = df[df["processed_title"].str.len() > 0].copy()

    x_train, x_test, y_train, y_test, s_train, s_test, idx_train, idx_test = train_test_split(
        df["processed_title"],
        df["label"].astype(int),
        df["source"],
        df.index,
        test_size=0.2,
        random_state=42,
        stratify=df["label"].astype(int),
    )

    sample_weights = (
        s_train.map({"GossipCop": 1.0, "PolitiFact": POLITIFACT_SAMPLE_WEIGHT, "Other": 1.0})
        .fillna(1.0)
        .to_numpy(dtype=float)
    )

    fitted_models: dict[str, Pipeline] = {}
    model_thresholds: dict[str, float] = {}
    metrics_by_model: dict[str, dict[str, Any]] = {}

    for name, (estimator, tune_thresh) in _build_models().items():
        t0 = time.perf_counter()
        pipeline = Pipeline(
            [
                (
                    "tfidf",
                    TfidfVectorizer(
                        ngram_range=(1, 2),
                        max_features=25000,
                        sublinear_tf=True,
                        min_df=2,
                    ),
                ),
                ("clf", estimator),
            ]
        )
        real_threshold = (
            _tune_real_threshold(pipeline, x_train, y_train, sample_weights)
            if tune_thresh
            else 0.5
        )
        pipeline.fit(x_train, y_train, clf__sample_weight=sample_weights)
        elapsed = time.perf_counter() - t0

        fitted_models[name] = pipeline
        model_thresholds[name] = real_threshold
        metrics_by_model[name] = _evaluate_model(
            pipeline,
            x_test,
            y_test,
            s_test,
            real_threshold,
            elapsed,
        )

    best_model_name = max(
        metrics_by_model,
        key=lambda m: (metrics_by_model[m]["macro_f1"], metrics_by_model[m]["politifact_recall_fake"]),
    )

    source_counts = (
        df.groupby(["source", "label"]).size().unstack(fill_value=0).reset_index()
    )
    source_breakdown = [
        {
            "source": str(row["source"]),
            "fake": int(row.get(0, 0)),
            "real": int(row.get(1, 0)),
            "total": int(row.get(0, 0) + row.get(1, 0)),
        }
        for _, row in source_counts.iterrows()
    ]

    word_counts = df["title"].str.split().str.len()
    dataset_summary = {
        "total_records": int(len(df)),
        "train_records": int(len(x_train)),
        "test_records": int(len(x_test)),
        "fake_count": int((df["label"] == 0).sum()),
        "real_count": int((df["label"] == 1).sum()),
        "avg_word_count": round(float(word_counts.mean()), 1),
        "median_word_count": int(word_counts.median()),
        "source_breakdown": source_breakdown,
    }

    report: dict[str, Any] = {
        "best_model": best_model_name,
        "models": metrics_by_model,
        "top_terms": _extract_top_terms(fitted_models["Logistic Regression"], top_k=15),
        "dataset_summary": dataset_summary,
        "test_samples": _build_test_samples(df.loc[idx_test]),
    }

    model_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)

    bundle = {
        "models": fitted_models,
        "thresholds": model_thresholds,
        "best_model": best_model_name,
        "label_map": {0: "Fake", 1: "Real"},
    }
    joblib.dump(bundle, model_path, compress=3)
    metrics_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    return report


if __name__ == "__main__":
    summary = train_and_save()
    print(f"Best model: {summary['best_model']}")
    for model_name, vals in summary["models"].items():
        print(
            f"  {model_name}: acc={vals['accuracy']:.4f}, macro_f1={vals['macro_f1']:.4f}, "
            f"rec_fake={vals['recall_fake']:.4f}, pf_rec_fake={vals['politifact_recall_fake']:.4f}, "
            f"thresh={vals['real_threshold']}, time={vals['train_time_sec']}s"
        )
