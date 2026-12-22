"""Inference and explanation helpers for trained fake news classifiers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import Pipeline

from src.preprocess import clean_text, preprocess_title, tokenize_and_stem

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "fake_news_models.joblib"
DEFAULT_METRICS_PATH = PROJECT_ROOT / "reports" / "model_metrics.json"
XGBOOST_MODEL_PATH = PROJECT_ROOT / "models" / "xgboost_fake_news.pkl"
XGBOOST_VECTORIZER_PATH = PROJECT_ROOT / "models" / "tfidf_vectorizer.pkl"


def load_model_bundle(
    model_path: Path = DEFAULT_MODEL_PATH,
    xgb_model_path: Path = XGBOOST_MODEL_PATH,
    xgb_vectorizer_path: Path = XGBOOST_VECTORIZER_PATH,
) -> dict[str, Any]:
    """Load persisted scikit-learn pipelines and attach standalone XGBoost if present."""
    bundle = joblib.load(model_path)
    if xgb_model_path.exists() and xgb_vectorizer_path.exists():
        xgb_model = joblib.load(xgb_model_path)
        xgb_vectorizer = joblib.load(xgb_vectorizer_path)
        bundle["models"]["XGBoost"] = Pipeline(
            [("tfidf", xgb_vectorizer), ("clf", xgb_model)]
        )
        bundle.setdefault("thresholds", {})["XGBoost"] = 0.5
    return bundle


def load_metrics(metrics_path: Path = DEFAULT_METRICS_PATH) -> dict[str, Any]:
    """Load saved evaluation metrics and dataset summary JSON."""
    return json.loads(metrics_path.read_text(encoding="utf-8"))


def _explain_prediction(
    pipeline: Pipeline,
    processed_text: str,
    top_k: int = 8,
) -> tuple[list[dict[str, Any]], int]:
    """Return top headline n-grams contributing to the prediction and matched feature count."""
    if not processed_text:
        return [], 0

    vectorizer = pipeline.named_steps["tfidf"]
    clf = pipeline.named_steps["clf"]
    vec = vectorizer.transform([processed_text])
    nonzero_idx = vec.nonzero()[1]
    matched_count = int(len(nonzero_idx))
    if matched_count == 0:
        return [], 0

    feature_names = vectorizer.get_feature_names_out()
    tfidf_scores = vec.toarray()[0]

    signals: list[dict[str, Any]] = []
    if hasattr(clf, "coef_"):
        weights = clf.coef_[0]
        for idx in nonzero_idx:
            contrib = float(tfidf_scores[idx] * weights[idx])
            signals.append(
                {
                    "term": str(feature_names[idx]),
                    "tfidf": round(float(tfidf_scores[idx]), 4),
                    "impact": round(contrib, 4),
                    "direction": "Real" if contrib >= 0 else "Fake",
                }
            )
        signals.sort(key=lambda item: abs(item["impact"]), reverse=True)
    elif isinstance(clf, ComplementNB):
        # ComplementNB stores complement log-probabilities: smaller value => higher class affinity.
        # Class 0 = Fake, Class 1 = Real, so positive (log_prob[0] - log_prob[1]) leans Real.
        log_ratio = clf.feature_log_prob_[0] - clf.feature_log_prob_[1]
        for idx in nonzero_idx:
            contrib = float(tfidf_scores[idx] * log_ratio[idx])
            signals.append(
                {
                    "term": str(feature_names[idx]),
                    "tfidf": round(float(tfidf_scores[idx]), 4),
                    "impact": round(contrib, 4),
                    "direction": "Real" if contrib >= 0 else "Fake",
                }
            )
        signals.sort(key=lambda item: abs(item["impact"]), reverse=True)
    elif hasattr(clf, "feature_log_prob_"):
        log_ratio = clf.feature_log_prob_[1] - clf.feature_log_prob_[0]
        for idx in nonzero_idx:
            contrib = float(tfidf_scores[idx] * log_ratio[idx])
            signals.append(
                {
                    "term": str(feature_names[idx]),
                    "tfidf": round(float(tfidf_scores[idx]), 4),
                    "impact": round(contrib, 4),
                    "direction": "Real" if contrib >= 0 else "Fake",
                }
            )
        signals.sort(key=lambda item: abs(item["impact"]), reverse=True)
    elif hasattr(clf, "get_booster"):
        # XGBoost native TreeSHAP contributions in log-odds space for class 1 (Real).
        import xgboost as xgb

        dmatrix = xgb.DMatrix(vec)
        contribs = clf.get_booster().predict(dmatrix, pred_contribs=True)[0]
        for idx in nonzero_idx:
            contrib = float(contribs[idx])
            signals.append(
                {
                    "term": str(feature_names[idx]),
                    "tfidf": round(float(tfidf_scores[idx]), 4),
                    "impact": round(contrib, 4),
                    "direction": "Real" if contrib >= 0 else "Fake",
                }
            )
        signals.sort(key=lambda item: abs(item["impact"]), reverse=True)
    else:
        for idx in nonzero_idx:
            signals.append(
                {
                    "term": str(feature_names[idx]),
                    "tfidf": round(float(tfidf_scores[idx]), 4),
                    "impact": round(float(tfidf_scores[idx]), 4),
                    "direction": "TF-IDF weight",
                }
            )
        signals.sort(key=lambda item: item["tfidf"], reverse=True)

    return signals[:top_k], matched_count


def _effective_real_threshold(
    bundle: dict[str, Any],
    model_name: str,
    fake_sensitivity_shift: float = 0.0,
) -> float:
    base_threshold = float(bundle.get("thresholds", {}).get(model_name, 0.5))
    # Raising the Real threshold makes the detector flag more headlines as Fake.
    return min(0.85, max(0.15, base_threshold + fake_sensitivity_shift))


def predict_headline(
    bundle: dict[str, Any],
    title: str,
    model_name: str | None = None,
    fake_sensitivity_shift: float = 0.0,
) -> dict[str, Any]:
    """Predict whether a single news headline is Fake (0) or Real (1)."""
    selected_model = model_name or bundle["best_model"]
    pipeline: Pipeline = bundle["models"][selected_model]

    cleaned = clean_text(title)
    tokens = tokenize_and_stem(title)
    processed = " ".join(tokens)

    if not processed:
        return {
            "model_name": selected_model,
            "valid_input": False,
            "label_id": None,
            "label_name": "Insufficient text",
            "prob_fake": 0.5,
            "prob_real": 0.5,
            "confidence": 0.5,
            "cleaned_text": cleaned,
            "tokens": tokens,
            "matched_vocab_count": 0,
            "top_signals": [],
        }

    probs = pipeline.predict_proba([processed])[0]
    prob_fake = float(probs[0])
    prob_real = float(probs[1])
    real_threshold = _effective_real_threshold(bundle, selected_model, fake_sensitivity_shift)
    pred_id = 1 if prob_real >= real_threshold else 0
    label_name = bundle["label_map"][pred_id]
    top_signals, matched_count = _explain_prediction(pipeline, processed)

    return {
        "model_name": selected_model,
        "valid_input": True,
        "label_id": pred_id,
        "label_name": label_name,
        "prob_fake": round(prob_fake, 4),
        "prob_real": round(prob_real, 4),
        "confidence": round(prob_real if pred_id == 1 else prob_fake, 4),
        "real_threshold": round(real_threshold, 3),
        "cleaned_text": cleaned,
        "tokens": tokens,
        "matched_vocab_count": matched_count,
        "top_signals": top_signals,
    }


def predict_batch(
    bundle: dict[str, Any],
    titles: list[str],
    model_name: str | None = None,
    fake_sensitivity_shift: float = 0.0,
) -> pd.DataFrame:
    """Predict Fake vs Real labels and probabilities for a batch of headlines."""
    selected_model = model_name or bundle["best_model"]
    pipeline: Pipeline = bundle["models"][selected_model]
    label_map: dict[int, str] = bundle["label_map"]
    real_threshold = _effective_real_threshold(bundle, selected_model, fake_sensitivity_shift)

    processed_list = [preprocess_title(t) for t in titles]
    non_empty_mask = [len(p) > 0 for p in processed_list]

    predictions: list[str] = ["Insufficient text"] * len(titles)
    prob_fakes: list[float | None] = [None] * len(titles)
    prob_reals: list[float | None] = [None] * len(titles)
    confidences: list[float | None] = [None] * len(titles)

    valid_indices = [i for i, ok in enumerate(non_empty_mask) if ok]
    if valid_indices:
        valid_texts = [processed_list[i] for i in valid_indices]
        probs = pipeline.predict_proba(valid_texts)
        for pos, orig_idx in enumerate(valid_indices):
            p_fake = float(probs[pos][0])
            p_real = float(probs[pos][1])
            pred_id = 1 if p_real >= real_threshold else 0
            predictions[orig_idx] = label_map[pred_id]
            prob_fakes[orig_idx] = round(p_fake, 4)
            prob_reals[orig_idx] = round(p_real, 4)
            confidences[orig_idx] = round(p_real if pred_id == 1 else p_fake, 4)

    return pd.DataFrame(
        {
            "Headline": titles,
            "Prediction": predictions,
            "Confidence": confidences,
            "Fake probability": prob_fakes,
            "Real probability": prob_reals,
        }
    )
