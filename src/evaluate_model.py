"""
Standalone evaluation: load fitted artefacts and re-print/plot all metrics.

Useful when you want to regenerate plots or inspect a saved model without
retraining. Train first via `python -m src.train_model`.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from src.preprocessing import clean_text

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "AI_Human.csv"
RESULTS_DIR = ROOT / "results"
MODELS_DIR = RESULTS_DIR / "models"
FIGURES_DIR = RESULTS_DIR / "figures"

RANDOM_STATE = 42
TEST_SIZE = 0.20
MAX_ROWS = 100_000


def _load_test_split():
    df = pd.read_csv(DATA_PATH).dropna(subset=["text", "generated"]).reset_index(drop=True)
    df["generated"] = df["generated"].astype(int)
    if MAX_ROWS is not None and len(df) > MAX_ROWS:
        per_class = MAX_ROWS // df["generated"].nunique()
        parts = [
            group.sample(n=min(len(group), per_class), random_state=RANDOM_STATE)
            for _, group in df.groupby("generated")
        ]
        df = pd.concat(parts, ignore_index=True).sample(
            frac=1, random_state=RANDOM_STATE
        ).reset_index(drop=True)
    df["clean"] = df["text"].astype(str).map(clean_text)
    _, X_test, _, y_test = train_test_split(
        df["clean"].values,
        df["generated"].values,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=df["generated"].values,
    )
    return X_test, y_test


def main():
    X_test, y_test = _load_test_split()
    vec = joblib.load(MODELS_DIR / "tfidf.joblib")
    Xte = vec.transform(X_test)

    summary = {}
    for name in ("logreg", "linear_svm", "naive_bayes"):
        path = MODELS_DIR / f"{name}.joblib"
        if not path.exists():
            print(f"[skip] {name} not trained yet")
            continue
        model = joblib.load(path)
        y_pred = model.predict(Xte)
        print(f"\n=== {name} ===")
        print(classification_report(y_test, y_pred, target_names=["Human", "AI"], digits=4))
        print("Confusion matrix:")
        print(confusion_matrix(y_test, y_pred))
        try:
            y_proba = model.predict_proba(Xte)[:, 1]
            auc = roc_auc_score(y_test, y_proba)
            print(f"ROC-AUC: {auc:.4f}")
            summary[name] = {"roc_auc": float(auc)}
        except AttributeError:
            pass

    if summary:
        with open(RESULTS_DIR / "roc_auc.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
