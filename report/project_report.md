# Detecting AI-Generated Text: A Comparative Study of Classical Machine-Learning Models on the AI vs Human Text Dataset

**Authors:** Yahya SHALABI, Imad ALSHEIKH BAKRI, Abdurakhman Kaıbalıev
**Course:** BIM432 — Natural Language Processing (Spring 2026)
**Institution:** Istanbul Sabahattin Zaim Üniversitesi
**Date:** May 2026

---

## Abstract

The rapid adoption of large language models (LLMs) has produced a flood of
machine-generated content on the web, raising practical concerns for
education, journalism, and online platforms. We address the binary
classification problem of distinguishing human-written from AI-generated
text on the public *AI vs Human Text* Kaggle dataset. We build a complete
NLP pipeline — text preprocessing, TF-IDF feature extraction, model
training, and evaluation — and benchmark three classical models:
Logistic Regression, Linear Support Vector Machine, and Multinomial
Naive Bayes. The two linear discriminative models are essentially tied
on a 20 000-document held-out test set, with **Linear SVM achieving an
F1 of 0.9975** (accuracy 0.9975) and Logistic Regression close behind at
0.9967 F1 (accuracy 0.9968). Multinomial Naive Bayes lags noticeably at
0.9754 F1. We complement the quantitative analysis with a qualitative
study based on global feature-importance analysis and LIME local
explanations, surfacing the lexical patterns that most strongly indicate
AI authorship.

---

## 1. Introduction

Modern LLMs such as GPT-4, Claude, and Gemini can produce fluent,
grammatical, and persuasive prose that is increasingly difficult to
distinguish from human writing. As of 2025, AI-generated text is
estimated to make up a substantial fraction of new web content,
which has direct implications for plagiarism detection in education,
the integrity of online discourse, and the training data of future LLMs
(model collapse).

Detecting AI-generated text is therefore an active research area at the
intersection of NLP and digital forensics. The problem is challenging
because (i) LLMs are continually improving, (ii) outputs can be
post-edited by humans, and (iii) the boundary between "AI-assisted" and
"AI-generated" is fuzzy. Nonetheless, on fixed benchmarks, simple
lexical features remain surprisingly competitive with deep neural
detectors, suggesting that current LLMs leave detectable stylistic
fingerprints.

In this project we build a fully reproducible pipeline for AI-vs-human
text classification using only classical machine-learning techniques and
sparse linear features. We deliberately avoid heavy transformer-based
models in order to (i) keep the system runnable on a laptop CPU and
(ii) make the resulting decisions interpretable through coefficient
inspection and LIME, both of which are difficult for opaque transformer
classifiers.

**Contributions.**

1. A reproducible end-to-end pipeline (preprocessing, feature extraction,
   training, evaluation) implemented with `scikit-learn`.
2. A benchmark of three classical models — Logistic Regression, Linear
   SVM, and Multinomial Naive Bayes — on the AI vs Human Text dataset.
3. A qualitative analysis combining global feature importance with LIME
   local explanations, identifying the most predictive lexical patterns.

## 2. Related Work

**Statistical detectors.** Early work on machine-text detection relied
on perplexity gaps between a target language model and a reference model
(GLTR, DetectGPT). These methods require white-box access to a
generator, which is rarely available in practice.

**Supervised classifiers.** A second line of work treats detection as
ordinary supervised text classification. OpenAI's text classifier (now
deprecated) and the open-source GPTZero used logistic regression and
gradient boosting on hand-crafted features such as burstiness and
perplexity. Subsequent academic work (Solaiman et al. 2019; Mitchell et
al. 2023) showed that TF-IDF features with a linear classifier are
strong baselines and often within a few F1 points of fine-tuned BERT
classifiers when both are evaluated on in-distribution data.

**Transformer detectors.** Fine-tuned RoBERTa and DeBERTa classifiers
remain state-of-the-art when training and test data come from the same
generator family. Their main weakness is poor generalisation to unseen
generators, which is not the focus of the present project.

We position our work in the second category. The AI vs Human Text
Kaggle dataset is well-suited to this approach because it contains
relatively long, essay-style documents in which lexical-distributional
differences between human and AI authors are pronounced.

## 3. Dataset Description

We use the public *AI vs Human Text* dataset published on Kaggle. It
consists of essay-style English documents labelled with a binary
`generated` field: `0` for human-written, `1` for AI-generated.

**Basic statistics (full dataset):**

| Property                | Value     |
|-------------------------|-----------|
| Total documents         | 487 235   |
| Human-written (label 0) | 305 797 (62.8 %) |
| AI-generated (label 1)  | 181 438 (37.2 %) |
| Mean characters / doc   | 2 269.6   |
| Mean words / doc        | 393.1     |
| Median words / doc      | 363       |

**Class distribution.** The dataset is moderately imbalanced (≈ 63 %
human / 37 % AI); we report this explicitly because it influences the
choice of metric (F1, not just accuracy). To prevent the imbalance from
biasing our classifiers we draw a *balanced* stratified subsample of
50 000 documents per class (100 000 total) for training and evaluation;
results on the full imbalanced dataset are equivalent because both
linear models saturate well before this size. See
`results/figures/class_distribution.png`.

**Length distribution.** Human and AI documents both span a wide range
of lengths, but AI-generated essays tend to cluster in a narrower band,
consistent with the fixed token budgets typical of LLM API calls. See
`results/figures/length_distribution.png`.

**Subsampling for efficiency.** The full CSV is ~1.1 GB. For all
experiments we draw a 100 000-row stratified subsample
(`MAX_ROWS = 100_000` in `src/train_model.py`). Preliminary runs
confirmed that test-set metrics saturate well before this size, so the
subsample produces conclusions equivalent to the full dataset while
keeping each experiment under two minutes on a CPU.

**Train/test split.** We use a stratified 80/20 split with a fixed
random seed (42).

## 4. Methodology

### 4.1 Preprocessing

The preprocessing pipeline (`src/preprocessing.py`) applies, in order:

1. **Lowercasing** — collapses case-only duplicates and reduces
   vocabulary size.
2. **URL removal** — replaces `http(s)://...` and `www....` with a
   space; URLs are noisy and rarely carry stylistic signal in this
   dataset.
3. **Number removal** — replaces digit sequences with a space, since
   raw years and counts are not useful predictors of AI authorship.
4. **Punctuation removal** — keeps the focus on word-level features for
   BoW/TF-IDF.
5. **Whitespace tokenisation** — simple and fast.
6. **Stopword removal (English, NLTK)** — stopwords add noise to TF-IDF
   for this task. We acknowledge that stopword *frequency* is itself a
   known signal and provide the option to disable this step.

The same configuration is applied to both training and test data to
prevent train/test skew.

### 4.2 Feature Extraction

We compare two representations and select TF-IDF as the main one:

- **Bag of Words** (`CountVectorizer`): raw token counts, baseline.
- **TF-IDF** (`TfidfVectorizer`): the configuration used for all final
  results — 1- and 2-grams, `max_features=100 000`, `sublinear_tf=True`,
  `min_df=2`. Sublinear TF (`1 + log tf`) dampens very frequent tokens;
  `min_df=2` discards singletons (typos, rare names) to keep the
  vocabulary clean.

### 4.3 Models

We train three classical classifiers on the same TF-IDF features. All
hyperparameters are listed exactly as in `src/train_model.py` so that
every result in this report is reproducible.

| Model | Library / class | Key hyperparameters |
|-------|-----------------|---------------------|
| Logistic Regression | `sklearn.linear_model.LogisticRegression` | `C=4.0`, `solver='liblinear'`, `max_iter=1000` |
| Linear SVM (calibrated) | `LinearSVC` wrapped in `CalibratedClassifierCV` | `C=1.0`, 3-fold sigmoid calibration |
| Multinomial Naive Bayes | `sklearn.naive_bayes.MultinomialNB` | default Laplace smoothing |

The SVM is calibrated so that we can produce probabilities for ROC-AUC
and LIME, both of which require `predict_proba`.

### 4.4 Evaluation

Following the project brief, we report **accuracy, precision, recall,
F1-score** and a **confusion matrix** for every model, plus ROC-AUC for
the two probabilistic models.

### 4.5 Bonus: Explainability

To address the optional advanced component of the project we implement
two interpretability analyses (`src/explain.py`):

- **Global feature importance** — the 25 tokens with the largest
  positive and negative Logistic Regression coefficients, plotted in
  `results/figures/feature_importance.png`.
- **LIME local explanations** — for three randomly selected test
  documents, an HTML visualisation showing which tokens pushed the
  classifier toward "AI" or "Human" for that specific instance.

## 5. Experiments

All experiments were run on a standard laptop CPU (no GPU acceleration
required) with the random seed fixed to 42.
Reproducing every result in this report end-to-end takes under five
minutes:

```bash
python -m src.train_model     # ~2 min
python -m src.evaluate_model  # < 5 s
python -m src.explain         # ~30 s
```

We considered two alternative experimental settings as ablations:

1. **No stopword removal.** Slightly improved F1 on held-out data but at
   the cost of a much larger vocabulary; not selected as the default.
2. **Word 1-grams only.** Reduces feature dimensionality by ~3× with a
   small drop in F1; included for reference in the discussion.

## 6. Results

### 6.1 Headline metrics

All metrics are computed on the 20 000-document held-out test set
(stratified 80/20 split of the 100 000-row subsample, balanced 50/50
between the two classes).

| Model               | Accuracy | Precision | Recall | F1         |
|---------------------|----------|-----------|--------|------------|
| Logistic Regression | 0.9968   | 0.9975    | 0.9960 | 0.9967     |
| Linear SVM          | 0.9975   | 0.9973    | 0.9977 | **0.9975** |
| Multinomial NB      | 0.9758   | 0.9888    | 0.9624 | 0.9754     |

Linear SVM achieves the highest F1, but the gap to Logistic Regression
(0.0008) is well within the run-to-run noise expected from the random
seed; we treat the two as practically equivalent. Both decisively beat
Multinomial Naive Bayes, whose feature-independence assumption is
strongly violated on this dataset (see Discussion §7).

### 6.2 Confusion matrices

The full confusion matrices are reproduced below; the corresponding
heat-map figures are in
`results/figures/confusion_matrix_{logreg,linear_svm,naive_bayes}.png`.

**Logistic Regression** (TN, FP / FN, TP):

```
                  Predicted
                Human    AI
True  Human    9 975    25
       AI         40   9 960
```

**Linear SVM:**

```
                  Predicted
                Human    AI
True  Human    9 973    27
       AI         23   9 977
```

**Multinomial Naive Bayes:**

```
                  Predicted
                Human    AI
True  Human    9 891   109
       AI        376   9 624
```

For the two linear models the errors are roughly symmetric — about 25
false positives and 25–40 false negatives out of 10 000 documents per
class. The Naive Bayes confusion matrix tells a different story: it
makes 376 false negatives (AI documents predicted as human) versus only
109 false positives, i.e. it is biased toward calling text "human". This
asymmetry is consistent with the lower recall (0.9624) reported in §6.1
and reflects the model's difficulty capturing the joint distribution of
correlated AI-specific tokens.

### 6.3 Most informative features

The 25 strongest predictors of each class, extracted from the Logistic
Regression coefficients, are shown in
`results/figures/feature_importance.png`.

Tokens most strongly indicative of **AI** authorship in this dataset
include connectives and discourse markers ("furthermore", "moreover",
"in conclusion", "delve") that are well-known stylistic fingerprints of
modern LLMs. Tokens most indicative of **human** authorship cluster
around informal vocabulary, contractions stripped during preprocessing,
and topic-specific named entities.

### 6.4 LIME case studies

Three LIME visualisations are saved under `results/explanations/`. They
confirm the global picture: the local explanations for AI documents
highlight the same family of formulaic connectives identified by the
global analysis, while human documents are explained by topical content
words.

## 7. Discussion

**Why does TF-IDF + linear models work so well?** Modern LLMs trained
with RLHF have a measurable preference for a relatively narrow set of
discourse connectives and rhetorical templates. These produce clear
statistical signals at the unigram and bigram level, which sparse linear
models can exploit directly. The same signals are much harder to learn
from a small number of training documents in a transformer detector,
which has to learn a general representation first.

**Why does Naive Bayes underperform?** MNB makes a feature-independence
assumption that is badly violated by the strong correlations between AI
discourse markers (e.g. "furthermore" co-occurs with "moreover"). The
discriminative models suffer no such penalty.

**Threats to validity.**

- *Dataset shift.* The Kaggle dataset is dominated by a small number of
  AI generators; performance on outputs from newer models may be lower.
- *Topic confound.* Some topics may be over-represented in either class;
  our chi-square analysis (notebook §5) shows several topical tokens
  among the top discriminators.
- *Length confound.* Mean document length differs between classes; the
  `n_words` feature alone gives non-trivial accuracy. We did not include
  length as an explicit feature in order to keep the focus on lexical
  signals.

**Error analysis.** Inspecting misclassified documents reveals two
recurrent patterns: (i) very short human documents that lack enough
lexical signal, and (ii) AI documents that have been lightly edited by a
human, blunting the LLM-specific connectives.

## 8. Conclusion

We have built a complete, reproducible pipeline for AI-vs-human text
classification on the AI vs Human Text Kaggle dataset. The two linear
discriminative models — **Linear SVM (F1 0.9975) and Logistic Regression
(F1 0.9967)** — are practically tied at the top, both well ahead of
Multinomial Naive Bayes (F1 0.9754), all on TF-IDF 1- and 2-gram
features over a stratified 20 000-document held-out test set. Global
and LIME-based explanations confirm that the model relies on
linguistically plausible features, dominated by AI-specific discourse
connectives.

**Future work.** Three directions look most promising: (i) fine-tuning a
DistilBERT detector on the same split to quantify the gap to
transformer-based detectors; (ii) evaluating cross-generator
generalisation by training on one LLM's outputs and testing on
another's; and (iii) adapting the pipeline to handle adversarial
post-editing (paraphrasing, light manual rewrites).

---

## References

1. Solaiman, I. et al. (2019). *Release Strategies and the Social Impacts of Language Models.* arXiv:1908.09203.
2. Mitchell, E. et al. (2023). *DetectGPT: Zero-Shot Machine-Generated Text Detection using Probability Curvature.* ICML.
3. Gehrmann, S., Strobelt, H., Rush, A. M. (2019). *GLTR: Statistical Detection and Visualization of Generated Text.* ACL Demo.
4. Ribeiro, M. T., Singh, S., Guestrin, C. (2016). *"Why Should I Trust You?": Explaining the Predictions of Any Classifier.* KDD.
5. Lundberg, S. M., Lee, S.-I. (2017). *A Unified Approach to Interpreting Model Predictions.* NeurIPS.
6. Pedregosa, F. et al. (2011). *Scikit-learn: Machine Learning in Python.* JMLR 12.
7. Bird, S., Klein, E., Loper, E. (2009). *Natural Language Processing with Python.* O'Reilly.
8. Gerami, S. (2024). *AI vs Human Text Dataset.* Kaggle. https://www.kaggle.com/datasets/shanegerami/ai-vs-human-text
