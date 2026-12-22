"""Cached resource and data loaders for the Fake News Detector Streamlit app."""

from __future__ import annotations

from typing import Any

import streamlit as st

from src.predictor import (
    DEFAULT_METRICS_PATH,
    DEFAULT_MODEL_PATH,
    load_metrics,
    load_model_bundle,
)


@st.cache_resource(max_entries=1, show_spinner="Loading classification models...")
def get_model_bundle() -> dict[str, Any]:
    """Load and cache the trained scikit-learn model bundle."""
    if not DEFAULT_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model bundle not found at {DEFAULT_MODEL_PATH}. Run `python src/train.py` first."
        )
    return load_model_bundle(DEFAULT_MODEL_PATH)


@st.cache_data(ttl="1h", show_spinner="Loading evaluation metrics...")
def get_metrics_report() -> dict[str, Any]:
    """Load and cache saved evaluation metrics and dataset statistics."""
    if not DEFAULT_METRICS_PATH.exists():
        raise FileNotFoundError(
            f"Metrics report not found at {DEFAULT_METRICS_PATH}. Run `python src/train.py` first."
        )
    return load_metrics(DEFAULT_METRICS_PATH)
