"""
Text preprocessing for the AI vs Human Text classification task.

Steps applied (justified in the report):
    1. Lowercasing                -> reduces vocabulary size, removes case-only duplicates.
    2. URL / number normalization -> URLs and digits rarely carry stylistic signal here.
    3. Punctuation removal        -> we keep word-level features for BoW/TF-IDF.
    4. Tokenization (whitespace)  -> simple, fast, language-agnostic.
    5. Stopword removal           -> stopwords add noise to TF-IDF for this task,
                                     but we keep an option to disable it because
                                     stopword *frequency* itself is a known signal
                                     for AI-vs-human detection.

The function `clean_text` is deliberately vectorisable (one string in, one string out)
so it can be plugged into sklearn pipelines or applied with pandas .map().
"""

from __future__ import annotations

import re
import string
from typing import Iterable

import nltk
from nltk.corpus import stopwords


# ---------------------------------------------------------------------------
# NLTK resources
# ---------------------------------------------------------------------------
def _ensure_nltk_resources() -> None:
    """Download the small NLTK resources we depend on, if missing."""
    for pkg in ("stopwords", "punkt"):
        try:
            nltk.data.find(f"corpora/{pkg}" if pkg == "stopwords" else f"tokenizers/{pkg}")
        except LookupError:
            nltk.download(pkg, quiet=True)


_ensure_nltk_resources()
_STOPWORDS = set(stopwords.words("english"))

_URL_RE = re.compile(r"http\S+|www\.\S+")
_NUM_RE = re.compile(r"\d+")
_PUNCT_TABLE = str.maketrans("", "", string.punctuation)
_WS_RE = re.compile(r"\s+")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def clean_text(
    text: str,
    *,
    lowercase: bool = True,
    remove_urls: bool = True,
    remove_numbers: bool = True,
    remove_punct: bool = True,
    remove_stopwords: bool = True,
) -> str:
    """Return a cleaned version of `text`.

    The default flags match the report's "standard preprocessing" configuration.
    """
    if not isinstance(text, str):
        return ""

    if lowercase:
        text = text.lower()
    if remove_urls:
        text = _URL_RE.sub(" ", text)
    if remove_numbers:
        text = _NUM_RE.sub(" ", text)
    if remove_punct:
        text = text.translate(_PUNCT_TABLE)

    tokens = text.split()
    if remove_stopwords:
        tokens = [t for t in tokens if t not in _STOPWORDS]

    return _WS_RE.sub(" ", " ".join(tokens)).strip()


def clean_series(texts: Iterable[str], **kwargs) -> list[str]:
    """Apply `clean_text` to an iterable of strings."""
    return [clean_text(t, **kwargs) for t in texts]


if __name__ == "__main__":
    sample = "Visit https://example.com NOW! In 2024, AI wrote 50% of online text."
    print("Raw   :", sample)
    print("Clean :", clean_text(sample))
