"""
Train and persist the AI-vs-Human text classifiers.

Run from the project root:
    python -m src.train_model
or:
    python src/train_model.py

Outputs (under results/):
    models/tfidf.joblib              -- fitted TF-IDF vectoriser
    models/logreg.joblib             -- Logistic Regression
    models/linear_svm.joblib         -- Linear SVM (calibrated for prob outputs)
    models/naive_bayes.joblib        -- Multinomial Naive Bayes
    metrics.json                     -- per-model accuracy / precision / recall / F1
    figures/confusion_matrix_*.png   -- one per model
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

from src.feature_extraction import build_tfidf
from src.preprocessing import clean_text

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "AI_Human.csv"
RESULTS_DIR = ROOT / "results"
MODELS_DIR = RESULTS_DIR / "models"
FIGURES_DIR = RESULTS_DIR / "figures"

RANDOM_STATE = 42
TEST_SIZE = 0.20
# Optional cap to keep development fast on a CPU. Set to None to use the full
# dataset; the default 100k stratified rows finishes in <2 min on a laptop and
# already saturates accuracy on this dataset.
MAX_ROWS: int | None = 100_000


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def load_dataset(path: Path = DATA_PATH, max_rows: int | None = MAX_ROWS) -> pd.DataFrame:
    """Load the Kaggle 'AI vs Human Text' CSV."""
    print(f"[load] reading {path}")
    df = pd.read_csv(path)
    df = df.dropna(subset=["text", "generated"]).reset_index(drop=True)
    df["generated"] = df["generated"].astype(int)

    if max_rows is not None and len(df) > max_rows:
        per_class = max_rows // df["generated"].nunique()
        parts = [
            group.sample(n=min(len(group), per_class), random_state=RANDOM_STATE)
            for _, group in df.groupby("generated")
        ]
        df = pd.concat(parts, ignore_index=True).sample(
            frac=1, random_state=RANDOM_STATE
        ).reset_index(drop=True)
        print(f"[load] stratified subsample -> {len(df):,} rows")
    print(f"[load] class distribution:\n{df['generated'].value_counts()}")
    return df


def prepare_splits(df: pd.DataFrame):
    print("[prep] cleaning text ...")
    t0 = time.time()
    df = df.copy()
    df["clean"] = df["text"].astype(str).map(clean_text)
    print(f"[prep] cleaned {len(df):,} docs in {time.time() - t0:.1f}s")

    X_train, X_test, y_train, y_test = train_test_split(
        df["clean"].values,
        df["generated"].values,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=df["generated"].values,
    )
    print(f"[prep] train={len(X_train):,}  test={len(X_test):,}")
    return X_train, X_test, y_train, y_test


def fit_vectoriser(X_train):
    print("[vec ] fitting TF-IDF (1-2 grams, max_features=100k) ...")
    t0 = time.time()
    vec = build_tfidf()
    Xtr = vec.fit_transform(X_train)
    print(f"[vec ] fitted in {time.time() - t0:.1f}s -> shape={Xtr.shape}")
    return vec, Xtr


def evaluate(name: str, model, Xte, y_test):
    from sklearn.metrics import (
        accuracy_score,
        precision_recall_fscore_support,
        confusion_matrix,
    )

    y_pred = model.predict(Xte)
    acc = accuracy_score(y_test, y_pred)
    p, r, f1, _ = precision_recall_fscore_support(
        y_test, y_pred, average="binary", zero_division=0
    )
    cm = confusion_matrix(y_test, y_pred).tolist()
    print(f"[eval] {name:>14}  acc={acc:.4f}  P={p:.4f}  R={r:.4f}  F1={f1:.4f}")
    return {
        "accuracy": float(acc),
        "precision": float(p),
        "recall": float(r),
        "f1": float(f1),
        "confusion_matrix": cm,
    }


def save_confusion_plot(name: str, cm, out_path: Path):
    import matplotlib.pyplot as plt
    import seaborn as sns

    fig, ax = plt.subplots(figsize=(4.5, 4))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=["Human", "AI"], yticklabels=["Human", "AI"], ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"Confusion matrix - {name}")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    df = load_dataset()
    X_train, X_test, y_train, y_test = prepare_splits(df)
    vec, Xtr = fit_vectoriser(X_train)
    Xte = vec.transform(X_test)

    models = {
        "logreg": LogisticRegression(
            max_iter=1000, n_jobs=-1, solver="liblinear", C=4.0,
        ),
        "linear_svm": CalibratedClassifierCV(
            LinearSVC(C=1.0), cv=3,
        ),
        "naive_bayes": MultinomialNB(),
    }

    metrics = {}
    for name, model in models.items():
        print(f"[fit ] training {name} ...")
        t0 = time.time()
        model.fit(Xtr, y_train)
        print(f"[fit ] {name} fitted in {time.time() - t0:.1f}s")

        m = evaluate(name, model, Xte, y_test)
        metrics[name] = m

        joblib.dump(model, MODELS_DIR / f"{name}.joblib")
        save_confusion_plot(name, np.array(m["confusion_matrix"]),
                            FIGURES_DIR / f"confusion_matrix_{name}.png")

    joblib.dump(vec, MODELS_DIR / "tfidf.joblib")
    with open(RESULTS_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print("\n=== Final results ===")
    for name, m in metrics.items():
        print(f"  {name:>14}  acc={m['accuracy']:.4f}  F1={m['f1']:.4f}")
    print(f"\n[done] artefacts written to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
