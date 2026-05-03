"""
Feature extraction for the AI vs Human Text classification task.

We provide two vectorisers:
    - Bag of Words (CountVectorizer)
    - TF-IDF       (TfidfVectorizer)  <-- our main feature representation.

TF-IDF with word 1-2 grams is reported in the literature to be a strong baseline
for AI-text detection on essay-style data, often within 1-2 points of BERT while
training in seconds on CPU. That is the configuration we use.
"""

from __future__ import annotations

from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer


def build_bow(max_features: int = 50_000, ngram_range: tuple[int, int] = (1, 1)) -> CountVectorizer:
    """Return an unfitted Bag-of-Words vectoriser."""
    return CountVectorizer(
        max_features=max_features,
        ngram_range=ngram_range,
        min_df=2,
    )


def build_tfidf(
    max_features: int = 100_000,
    ngram_range: tuple[int, int] = (1, 2),
    sublinear_tf: bool = True,
) -> TfidfVectorizer:
    """Return an unfitted TF-IDF vectoriser.

    Defaults:
        - 1- and 2-grams: captures unigrams + simple phrases.
        - sublinear_tf:   1 + log(tf), dampens the effect of very frequent tokens.
        - min_df=2:       drops singletons (typos, rare names) -> smaller, cleaner vocab.
    """
    return TfidfVectorizer(
        max_features=max_features,
        ngram_range=ngram_range,
        sublinear_tf=sublinear_tf,
        min_df=2,
    )
