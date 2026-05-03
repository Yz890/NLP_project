"""
Explainability bonus component: feature importance + LIME local explanations.

Implements two of the optional advanced techniques required for a higher grade:
    1. Global feature importance: top tokens with the largest positive/negative
       Logistic Regression coefficients (i.e. the words most predictive of AI vs human).
    2. Local explanations with LIME for individual predictions, saved as HTML.

Run:
    python -m src.explain
"""

from __future__ import annotations

from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline

from src.preprocessing import clean_text

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "AI_Human.csv"
RESULTS_DIR = ROOT / "results"
MODELS_DIR = RESULTS_DIR / "models"
FIGURES_DIR = RESULTS_DIR / "figures"
EXPLAIN_DIR = RESULTS_DIR / "explanations"


def global_importance(top_k: int = 25) -> None:
    """Plot top-k tokens that push prediction towards 'AI' and towards 'Human'."""
    vec = joblib.load(MODELS_DIR / "tfidf.joblib")
    model = joblib.load(MODELS_DIR / "logreg.joblib")
    feature_names = np.array(vec.get_feature_names_out())
    coefs = model.coef_.ravel()

    top_ai = np.argsort(coefs)[-top_k:][::-1]
    top_hu = np.argsort(coefs)[:top_k]

    fig, axes = plt.subplots(1, 2, figsize=(11, 6))
    axes[0].barh(feature_names[top_ai][::-1], coefs[top_ai][::-1], color="#d62728")
    axes[0].set_title(f"Top {top_k} tokens predicting AI")
    axes[0].set_xlabel("Logistic Regression coefficient")

    axes[1].barh(feature_names[top_hu][::-1], coefs[top_hu][::-1], color="#1f77b4")
    axes[1].set_title(f"Top {top_k} tokens predicting Human")
    axes[1].set_xlabel("Logistic Regression coefficient")

    fig.tight_layout()
    out = FIGURES_DIR / "feature_importance.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"[explain] global feature importance -> {out}")


def lime_examples(n: int = 3) -> None:
    """Generate LIME explanations for a few test examples."""
    try:
        from lime.lime_text import LimeTextExplainer
    except ImportError:
        print("[explain] lime not installed; pip install lime")
        return

    EXPLAIN_DIR.mkdir(parents=True, exist_ok=True)
    vec = joblib.load(MODELS_DIR / "tfidf.joblib")
    model = joblib.load(MODELS_DIR / "logreg.joblib")
    pipe = make_pipeline(vec, model)

    df = pd.read_csv(DATA_PATH).dropna(subset=["text", "generated"]).sample(
        n=n, random_state=0
    ).reset_index(drop=True)

    explainer = LimeTextExplainer(class_names=["Human", "AI"])
    for i, row in df.iterrows():
        text = clean_text(str(row["text"]))[:1500]  # cap length for speed
        exp = explainer.explain_instance(text, pipe.predict_proba, num_features=10)
        out = EXPLAIN_DIR / f"lime_example_{i}_true={int(row['generated'])}.html"
        exp.save_to_file(str(out))
        print(f"[explain] LIME -> {out}")


def main():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    global_importance()
    lime_examples()


if __name__ == "__main__":
    main()
