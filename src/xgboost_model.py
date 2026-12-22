"""XGBoost-based Fake News Classification pipeline for FakeNewsNet headlines.

This module reuses the project's existing dataset and preprocessing utilities
(`src.preprocess`) to train, evaluate, save, and query a CPU-only XGBoost
classifier without data leakage.

Note:
    Model predictions capture statistical patterns learned from historical
    FakeNewsNet headline wording (GossipCop and PolitiFact). They do not
    verify or prove whether a news article is factually true or false.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from xgboost import XGBClassifier

# Ensure project-root imports work whether invoked via `python src/xgboost_model.py`
# or imported as `from src.xgboost_model import predict_headline`.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocess import clean_text, extract_source, preprocess_title  # noqa: E402

DATA_PATH = PROJECT_ROOT / "data" / "clean_data" / "fakenewsnet_cleaned.csv"
MODEL_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODEL_DIR / "xgboost_fake_news.pkl"
VECTORIZER_PATH = MODEL_DIR / "tfidf_vectorizer.pkl"

LABEL_NAMES = {0: "FAKE", 1: "REAL"}
VALID_LABELS = frozenset({0, 1})
RANDOM_STATE = 42


def load_and_validate_dataset(data_path: Path = DATA_PATH) -> pd.DataFrame:
    """Step 1 & 2: Load FakeNewsNet CSV, handle missing values, and validate labels.

    The original CSV file on disk is never modified; all cleaning occurs in memory.
    """
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found at: {data_path}")

    # Load only required columns (skipping the large tweet_ids column for speed).
    df = pd.read_csv(data_path, usecols=["id", "title", "label"])
    initial_rows = len(df)

    # Drop rows with missing headline text or missing label.
    df = df.dropna(subset=["title", "label"]).copy()
    df["title"] = df["title"].astype(str).str.strip()
    df = df[df["title"].str.len() > 0].copy()

    # Coerce labels to numeric and confirm only valid binary values {0, 1} remain.
    numeric_labels = pd.to_numeric(df["label"], errors="coerce")
    invalid_mask = numeric_labels.isna() | ~numeric_labels.isin(VALID_LABELS)
    if invalid_mask.any():
        invalid_count = int(invalid_mask.sum())
        bad_values = df.loc[invalid_mask, "label"].unique().tolist()[:10]
        raise ValueError(
            f"Found {invalid_count} invalid label(s) outside {{0, 1}}: {bad_values}"
        )
    df["label"] = numeric_labels.astype(int)

    # Reuse the repository's shared text cleaning and stemming logic so training
    # and inference always apply identical preprocessing.
    df["normalized_title"] = df["title"].apply(clean_text)
    df["processed_title"] = df["title"].apply(preprocess_title)
    df["source"] = df["id"].apply(extract_source)

    # Remove rows that become empty after removing URLs, punctuation, and stopwords.
    empty_processed = int((df["processed_title"].str.len() == 0).sum())
    df = df[df["processed_title"].str.len() > 0].copy()

    # Drop normalized headline groups with conflicting labels (e.g., identical text
    # differing only by letter casing or punctuation) so contradictory examples do
    # not contaminate training or evaluation.
    label_nunique = df.groupby("normalized_title")["label"].nunique()
    conflicting_groups = label_nunique[label_nunique > 1].index
    conflicting_rows = int(df["normalized_title"].isin(conflicting_groups).sum())
    if conflicting_rows > 0:
        df = df[~df["normalized_title"].isin(conflicting_groups)].copy()

    df = df.reset_index(drop=True)

    print(f"Loaded dataset: {data_path}")
    print(
        f"  Rows: {initial_rows:,} raw -> {len(df):,} valid "
        f"(dropped {empty_processed} empty after preprocessing, "
        f"{conflicting_rows} with conflicting normalized titles)"
    )
    print(
        f"  Class counts: FAKE (0) = {int((df['label'] == 0).sum()):,}, "
        f"REAL (1) = {int((df['label'] == 1).sum()):,}"
    )
    print(f"  Unique normalized headlines: {df['normalized_title'].nunique():,}")
    return df


def split_dataset(
    df: pd.DataFrame,
    n_splits: int = 5,
    random_state: int = RANDOM_STATE,
) -> tuple[np.ndarray, np.ndarray]:
    """Step 3: Split with StratifiedGroupKFold so identical headlines never leak.

    Grouping by `normalized_title` ensures exact and case/punctuation-identical
    duplicates are always kept together in either the training fold or test fold.
    """
    splitter = StratifiedGroupKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state,
    )
    train_idx, test_idx = next(
        splitter.split(df, df["label"], groups=df["normalized_title"])
    )

    # Verify zero group overlap between training and testing sets.
    train_groups = set(df.iloc[train_idx]["normalized_title"])
    test_groups = set(df.iloc[test_idx]["normalized_title"])
    overlap = train_groups & test_groups
    assert len(overlap) == 0, f"Data leakage detected: {len(overlap)} overlapping groups!"

    train_fake = int((df.iloc[train_idx]["label"] == 0).sum())
    train_real = int((df.iloc[train_idx]["label"] == 1).sum())
    test_fake = int((df.iloc[test_idx]["label"] == 0).sum())
    test_real = int((df.iloc[test_idx]["label"] == 1).sum())

    print("\nStratifiedGroupKFold split (fold 1 of 5, ~80/20):")
    print(f"  Train: {len(train_idx):,} rows (FAKE={train_fake:,}, REAL={train_real:,})")
    print(f"  Test:  {len(test_idx):,} rows (FAKE={test_fake:,}, REAL={test_real:,})")
    print("  Overlapping normalized headlines between train and test: 0")
    return train_idx, test_idx


def build_tfidf_features(
    train_texts: pd.Series,
    test_texts: pd.Series,
) -> tuple[TfidfVectorizer, Any, Any]:
    """Step 4: Fit TF-IDF strictly on training headlines and transform both splits."""
    vectorizer = TfidfVectorizer(
        max_features=10000,
        ngram_range=(1, 2),
        min_df=2,
    )
    # Crucial leakage guard: fit only on training data, transform test separately.
    x_train = vectorizer.fit_transform(train_texts)
    x_test = vectorizer.transform(test_texts)

    print("\nTF-IDF vectorization:")
    print(f"  Vocabulary size: {len(vectorizer.vocabulary_):,} features")
    print(f"  Train matrix shape: {x_train.shape} | Test matrix shape: {x_test.shape}")
    return vectorizer, x_train, x_test


def train_xgboost_classifier(x_train: Any, y_train: pd.Series) -> tuple[XGBClassifier, float]:
    """Step 5: Train a CPU-only XGBClassifier with train-only class balancing.

    Because label 0 (FAKE) is the minority class (~24.5%) and label 1 (REAL) is
    the majority class (~75.5%), `scale_pos_weight = n_fake_train / n_real_train`
    scales down the majority REAL gradient so FAKE recall and F1 do not collapse.
    """
    n_fake = int((y_train == 0).sum())
    n_real = int((y_train == 1).sum())
    scale_pos_weight = n_fake / n_real

    model = XGBClassifier(
        n_estimators=200,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        tree_method="hist",
        device="cpu",
        objective="binary:logistic",
        eval_metric="logloss",
        scale_pos_weight=scale_pos_weight,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    print("\nTraining XGBClassifier (CPU hist)...")
    print(f"  scale_pos_weight (computed on train only): {scale_pos_weight:.4f}")
    t0 = time.perf_counter()
    model.fit(x_train, y_train)
    elapsed = time.perf_counter() - t0
    print(f"  Training completed in {elapsed:.2f}s")
    return model, elapsed


def evaluate_model(
    model: XGBClassifier,
    x_test: Any,
    y_test: pd.Series,
    sources_test: pd.Series,
) -> dict[str, Any]:
    """Step 6 & 7: Compute overall and class-specific metrics, emphasizing FAKE."""
    y_prob_real = model.predict_proba(x_test)[:, 1]
    y_pred = (y_prob_real >= 0.5).astype(int)

    acc = float(accuracy_score(y_test, y_pred))
    roc_auc = float(roc_auc_score(y_test, y_prob_real))
    macro_f1 = float(f1_score(y_test, y_pred, average="macro"))
    weighted_prec = float(precision_score(y_test, y_pred, average="weighted"))
    weighted_rec = float(recall_score(y_test, y_pred, average="weighted"))
    weighted_f1 = float(f1_score(y_test, y_pred, average="weighted"))

    fake_prec = float(precision_score(y_test, y_pred, pos_label=0))
    fake_rec = float(recall_score(y_test, y_pred, pos_label=0))
    fake_f1 = float(f1_score(y_test, y_pred, pos_label=0))

    real_prec = float(precision_score(y_test, y_pred, pos_label=1))
    real_rec = float(recall_score(y_test, y_pred, pos_label=1))
    real_f1 = float(f1_score(y_test, y_pred, pos_label=1))

    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])

    print("\n=== Test Set Evaluation ===")
    print(f"Accuracy:           {acc:.4f}")
    print(f"ROC-AUC:            {roc_auc:.4f}")
    print(f"Macro F1-score:     {macro_f1:.4f}")
    print(f"Weighted Precision: {weighted_prec:.4f}")
    print(f"Weighted Recall:    {weighted_rec:.4f}")
    print(f"Weighted F1-score:  {weighted_f1:.4f}")

    print("\n--- FAKE Class Focus (label = 0) ---")
    print(f"FAKE Precision:     {fake_prec:.4f}")
    print(f"FAKE Recall:        {fake_rec:.4f}")
    print(f"FAKE F1-score:      {fake_f1:.4f}")

    print("\n--- Classification Report ---")
    print(
        classification_report(
            y_test,
            y_pred,
            labels=[0, 1],
            target_names=["FAKE (0)", "REAL (1)"],
            digits=4,
        )
    )

    print("Confusion Matrix (rows = Actual, cols = Predicted):")
    print("                 Pred FAKE (0)  Pred REAL (1)")
    print(f"  Actual FAKE (0)    {cm[0, 0]:>8d}       {cm[0, 1]:>8d}")
    print(f"  Actual REAL (1)    {cm[1, 0]:>8d}       {cm[1, 1]:>8d}")

    # Report per-source metrics because GossipCop heavily outnumbers PolitiFact.
    print("\n--- Per-Source Breakdown ---")
    for source_name in ("GossipCop", "PolitiFact"):
        mask = sources_test == source_name
        if mask.any():
            src_acc = float(accuracy_score(y_test[mask], y_pred[mask]))
            src_fake_rec = float(recall_score(y_test[mask], y_pred[mask], pos_label=0))
            src_fake_f1 = float(f1_score(y_test[mask], y_pred[mask], pos_label=0))
            print(
                f"  {source_name:10s} (n={int(mask.sum()):4d}): "
                f"acc={src_acc:.4f}, FAKE recall={src_fake_rec:.4f}, FAKE F1={src_fake_f1:.4f}"
            )

    return {
        "accuracy": round(acc, 4),
        "roc_auc": round(roc_auc, 4),
        "macro_f1": round(macro_f1, 4),
        "precision_weighted": round(weighted_prec, 4),
        "recall_weighted": round(weighted_rec, 4),
        "f1_weighted": round(weighted_f1, 4),
        "fake_precision": round(fake_prec, 4),
        "fake_recall": round(fake_rec, 4),
        "fake_f1": round(fake_f1, 4),
        "real_precision": round(real_prec, 4),
        "real_recall": round(real_rec, 4),
        "real_f1": round(real_f1, 4),
        "confusion_matrix": cm.tolist(),
    }


def save_artifacts(
    model: XGBClassifier,
    vectorizer: TfidfVectorizer,
    model_path: Path = MODEL_PATH,
    vectorizer_path: Path = VECTORIZER_PATH,
) -> None:
    """Step 8: Persist the trained XGBoost model and TF-IDF vectorizer with Joblib."""
    model_path.parent.mkdir(parents=True, exist_ok=True)
    vectorizer_path.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, model_path)
    joblib.dump(vectorizer, vectorizer_path)
    print("\nSaved artifacts:")
    print(f"  XGBoost model:    {model_path}")
    print(f"  TF-IDF vectorizer:{vectorizer_path}")


def load_artifacts(
    model_path: Path = MODEL_PATH,
    vectorizer_path: Path = VECTORIZER_PATH,
) -> tuple[XGBClassifier, TfidfVectorizer]:
    """Load persisted XGBoost classifier and TF-IDF vectorizer from disk."""
    if not model_path.exists():
        raise FileNotFoundError(
            f"Saved XGBoost model not found at {model_path}. Run `python src/xgboost_model.py` first."
        )
    if not vectorizer_path.exists():
        raise FileNotFoundError(
            f"Saved TF-IDF vectorizer not found at {vectorizer_path}. Run `python src/xgboost_model.py` first."
        )
    return joblib.load(model_path), joblib.load(vectorizer_path)


def predict_headline(
    headline: str,
    model: XGBClassifier | None = None,
    vectorizer: TfidfVectorizer | None = None,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Step 9: Predict FAKE or REAL and return the model's predicted probabilities.

    Args:
        headline: Raw news headline string to classify.
        model: Optional pre-loaded `XGBClassifier`. Loaded from `MODEL_PATH` if omitted.
        vectorizer: Optional pre-loaded `TfidfVectorizer`. Loaded from `VECTORIZER_PATH` if omitted.
        threshold: Probability cutoff for class 1 (REAL); values below predict FAKE.

    Returns:
        Dictionary with predicted label, probability of the predicted class,
        per-class probabilities (`prob_fake`, `prob_real`), processed text,
        and a reminder that predictions do not verify factual truth.
    """
    if model is None or vectorizer is None:
        loaded_model, loaded_vectorizer = load_artifacts()
        if model is None:
            model = loaded_model
        if vectorizer is None:
            vectorizer = loaded_vectorizer

    processed = preprocess_title(headline)
    if not processed:
        return {
            "headline": headline,
            "processed_title": "",
            "label_id": None,
            "prediction": "INSUFFICIENT TEXT",
            "predicted_probability": None,
            "prob_fake": None,
            "prob_real": None,
            "note": "No usable tokens remained after cleaning and stopword removal.",
        }

    features = vectorizer.transform([processed])
    probs = model.predict_proba(features)[0]
    prob_fake = float(probs[0])
    prob_real = float(probs[1])
    pred_id = 1 if prob_real >= threshold else 0

    return {
        "headline": headline,
        "processed_title": processed,
        "label_id": pred_id,
        "prediction": LABEL_NAMES[pred_id],
        "predicted_probability": round(prob_real if pred_id == 1 else prob_fake, 4),
        "prob_fake": round(prob_fake, 4),
        "prob_real": round(prob_real, 4),
        "note": (
            "Model score reflects learned FakeNewsNet headline patterns and does not "
            "prove whether the underlying news article is factually true."
        ),
    }


def train_and_evaluate() -> dict[str, Any]:
    """Run the full training, evaluation, and artifact-saving pipeline."""
    df = load_and_validate_dataset(DATA_PATH)
    train_idx, test_idx = split_dataset(df)

    train_df = df.iloc[train_idx]
    test_df = df.iloc[test_idx]

    vectorizer, x_train, x_test = build_tfidf_features(
        train_df["processed_title"],
        test_df["processed_title"],
    )
    model, _ = train_xgboost_classifier(x_train, train_df["label"])
    metrics = evaluate_model(model, x_test, test_df["label"], test_df["source"])
    save_artifacts(model, vectorizer)
    return metrics


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train or run inference with the XGBoost Fake News Classifier."
    )
    parser.add_argument(
        "--predict",
        type=str,
        default=None,
        help="Predict FAKE or REAL for a single headline using saved artifacts.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    if args.predict is not None:
        result = predict_headline(args.predict)
        print(f"Headline: {result['headline']}")
        print(f"Prediction: {result['prediction']}")
        if result["predicted_probability"] is not None:
            print(
                f"Predicted probability: {result['predicted_probability']:.4f} "
                f"(FAKE={result['prob_fake']:.4f}, REAL={result['prob_real']:.4f})"
            )
        print(f"Note: {result['note']}")
    else:
        train_and_evaluate()
