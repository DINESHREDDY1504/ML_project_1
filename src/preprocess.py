"""Shared text preprocessing utilities for fake news classification."""

from __future__ import annotations

import re

from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

IMPORTANT_NEGATIONS = frozenset({"not", "no", "nor", "never"})
CUSTOM_STOPWORDS = ENGLISH_STOP_WORDS - IMPORTANT_NEGATIONS

_URL_RE = re.compile(r"http\S+|www\S+", re.IGNORECASE)
_NON_ALNUM_RE = re.compile(r"[^a-zA-Z0-9\s]")
_WHITESPACE_RE = re.compile(r"\s+")
_STEMMER = PorterStemmer()


def clean_text(text: str | None) -> str:
    """Normalize headline text by lowercasing and removing URLs and punctuation."""
    if not isinstance(text, str):
        return ""
    lowered = text.lower()
    no_urls = _URL_RE.sub("", lowered)
    alnum_only = _NON_ALNUM_RE.sub("", no_urls)
    return _WHITESPACE_RE.sub(" ", alnum_only).strip()


def tokenize_and_stem(text: str | None) -> list[str]:
    """Clean, tokenize, filter stopwords (keeping negations), and stem tokens."""
    cleaned = clean_text(text)
    if not cleaned:
        return []
    return [
        _STEMMER.stem(token)
        for token in cleaned.split()
        if token not in CUSTOM_STOPWORDS
    ]


def preprocess_title(text: str | None) -> str:
    """Return space-joined preprocessed tokens ready for TF-IDF vectorization."""
    return " ".join(tokenize_and_stem(text))


def extract_source(record_id: str | None) -> str:
    """Extract normalized news source name from a FakeNewsNet record id."""
    if not isinstance(record_id, str):
        return "Other"
    lowered = record_id.strip().lower()
    if lowered.startswith("gossipcop"):
        return "GossipCop"
    if lowered.startswith("politifact"):
        return "PolitiFact"
    return "Other"
