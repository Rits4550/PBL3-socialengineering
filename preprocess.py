"""Train and evaluate the email phishing classifier.

Uses an untouched source-held-out test set when the MAEJOR CSV contains the
expected TREC source column; otherwise uses stratified train/validation/test
splits. All text vectorization is fitted on training data only.
"""
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.naive_bayes import ComplementNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, average_precision_score, classification_report,
    confusion_matrix, f1_score, precision_recall_curve, precision_score,
    recall_score, roc_auc_score,
)

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "meajor" / "meajor_cleaned_preprocessed.csv"
MODEL_PATH = ROOT / "model.joblib"
VECTORIZER_PATH = ROOT / "vectorizer.joblib"
METADATA_PATH = ROOT / "model_metadata.json"
RANDOM_STATE = 42


def normalize_labels(labels):
    """Normalize common binary email labels; class 1 always means phishing."""
    aliases = {
        "0": 0, "legitimate": 0, "ham": 0, "benign": 0, "safe": 0, "normal": 0,
        "1": 1, "phishing": 1, "phish": 1, "spam": 1, "malicious": 1, "fraud": 1,
    }
    normalized = []
    unknown = set()
    for value in labels:
        if pd.isna(value):
            normalized.append(np.nan)
            continue
        key = str(value).strip().lower()
        if key in aliases:
            normalized.append(aliases[key])
        else:
            try:
                number = int(float(key))
                if number in (0, 1):
                    normalized.append(number)
                else:
                    unknown.add(str(value))
                    normalized.append(np.nan)
            except (TypeError, ValueError):
                unknown.add(str(value))
                normalized.append(np.nan)
    if unknown:
        raise ValueError(
            "Unrecognized label values: " + ", ".join(sorted(unknown)) +
            ". Update normalize_labels() after checking the dataset's label definition."
        )
    return pd.Series(normalized, index=labels.index, dtype="int64")


def load_dataset(path=DATA_PATH):
    if not Path(path).exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}\n"
            "Place MAEJOR's cleaned CSV at data/meajor/meajor_cleaned_preprocessed.csv."
        )
    df = pd.read_csv(path)
    required = {"label", "subject", "body"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")
    df = df.dropna(subset=["label"]).copy()
    df["label"] = normalize_labels(df["label"])
    df["subject"] = df["subject"].fillna("").astype(str)
    df["body"] = df["body"].fillna("").astype(str)
    df["text"] = (df["subject"].str.strip() + " " + df["body"].str.strip()).str.strip()
    df = df[df["text"].str.len() > 0].copy()
    counts = df["label"].value_counts()
    if set(counts.index) != {0, 1} or counts.min() < 5:
        raise ValueError(
            "Need at least 5 legitimate (0) and 5 phishing (1) emails. "
            f"Found: {counts.to_dict()}"
        )
    return df.reset_index(drop=True)


def split_dataset(df):
    """Prefer TREC5 source holdout; never fit on the held-out source."""
    if "source" in df.columns:
        source = df["source"].astype(str).str.lower().str.strip()
        train_mask = source.isin(["trec6", "trec7"])
        test_mask = source.eq("trec5")
        if train_mask.sum() and test_mask.sum():
            train_pool = df.loc[train_mask].copy()
            test = df.loc[test_mask].copy()
            if train_pool["label"].nunique() == 2 and test["label"].nunique() == 2:
                train, validation = train_test_split(
                    train_pool, test_size=0.2, random_state=RANDOM_STATE,
                    stratify=train_pool["label"]
                )
                print("Evaluation protocol: train on TREC6/TREC7; final test on untouched TREC5.")
                return train.copy(), validation.copy(), test.copy(), "source_holdout_trec5"

    train_validation, test = train_test_split(
        df, test_size=0.20, random_state=RANDOM_STATE, stratify=df["label"]
    )
    train, validation = train_test_split(
        train_validation, test_size=0.20, random_state=RANDOM_STATE,
        stratify=train_validation["label"]
    )
    print("Evaluation protocol: stratified random train/validation/test split.")
    return train.copy(), validation.copy(), test.copy(), "stratified_random"


def build_vectorizer():
    """Combine word context with character patterns that help catch obfuscation."""
    return FeatureUnion([
        ("word_tfidf", TfidfVectorizer(
            analyzer="word", ngram_range=(1, 2), max_features=80000,
            min_df=2, sublinear_tf=True, strip_accents="unicode",
            lowercase=True, dtype=np.float32
        )),
        ("char_tfidf", TfidfVectorizer(
            analyzer="char_wb", ngram_range=(3, 5), max_features=80000,
            min_df=2, sublinear_tf=True, lowercase=True, dtype=np.float32
        )),
    ], n_jobs=1)


def candidate_models():
    return {
        "Logistic Regression (word + char TF-IDF)": LogisticRegression(
            C=2.0, max_iter=2000, class_weight="balanced",
            solver="liblinear", random_state=RANDOM_STATE
        ),
        "Complement Naive Bayes (word + char TF-IDF)": ComplementNB(alpha=0.5),
        "SGD Logistic (word + char TF-IDF)": SGDClassifier(
            loss="log_loss", alpha=1e-5, max_iter=2000, tol=1e-4,
            class_weight="balanced", random_state=RANDOM_STATE
        ),
    }


def phishing_probabilities(model, matrix):
    classes = list(model.classes_)
    if 1 not in classes:
        raise ValueError("Training did not produce phishing class 1.")
    return model.predict_proba(matrix)[:, classes.index(1)]


def select_threshold(y_true, probabilities):
    """Choose an F1-maximizing threshold on validation data only."""
    precision, recall, thresholds = precision_recall_curve(y_true, probabilities)
    if len(thresholds) == 0:
        return 0.5
    p, r = precision[:-1], recall[:-1]
    f1 = np.divide(2 * p * r, p + r, out=np.zeros_like(p), where=(p + r) > 0)
    best = int(np.argmax(f1))
    return float(np.clip(thresholds[best], 0.05, 0.95))


def metric_pack(y_true, probabilities, threshold):
    predictions = (probabilities >= threshold).astype(int)
    return {
        "threshold": round(float(threshold), 4),
        "accuracy": round(float(accuracy_score(y_true, predictions)), 4),
        "precision_phishing": round(float(precision_score(y_true, predictions, zero_division=0)), 4),
        "recall_phishing": round(float(recall_score(y_true, predictions, zero_division=0)), 4),
        "f1_phishing": round(float(f1_score(y_true, predictions, zero_division=0)), 4),
        "pr_auc": round(float(average_precision_score(y_true, probabilities)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, probabilities)), 4),
        "confusion_matrix": confusion_matrix(y_true, predictions, labels=[0, 1]).tolist(),
    }


def main():
    df = load_dataset()
    print(f"Dataset rows: {len(df)}")
    print("Label distribution (0=legitimate, 1=phishing):")
    print(df["label"].value_counts().sort_index().to_string())

    train_df, val_df, test_df, split_method = split_dataset(df)
    print(f"Train: {len(train_df)} | Validation: {len(val_df)} | Test: {len(test_df)}")

    vectorizer = build_vectorizer()
    x_train = vectorizer.fit_transform(train_df["text"])
    x_val = vectorizer.transform(val_df["text"])
    x_test = vectorizer.transform(test_df["text"])
    y_train, y_val, y_test = train_df["label"], val_df["label"], test_df["label"]
    print(f"Feature matrix: train={x_train.shape}, validation={x_val.shape}, test={x_test.shape}")

    comparison = []
    trained = {}
    for name, estimator in candidate_models().items():
        print(f"\nTraining {name}...")
        start = time.time()
        model = clone(estimator)
        model.fit(x_train, y_train)
        val_prob = phishing_probabilities(model, x_val)
        threshold = select_threshold(y_val, val_prob)
        metrics = metric_pack(y_val, val_prob, threshold)
        metrics.update({"model": name, "validation_seconds": round(time.time() - start, 2)})
        comparison.append(metrics)
        trained[name] = (model, threshold)
        print(
            f"Validation: F1={metrics['f1_phishing']:.4f}, "
            f"precision={metrics['precision_phishing']:.4f}, "
            f"recall={metrics['recall_phishing']:.4f}, "
            f"PR-AUC={metrics['pr_auc']:.4f}, threshold={threshold:.3f}"
        )

    # PR-AUC chooses ranking quality; F1 breaks ties. Test data is not used for selection.
    comparison.sort(key=lambda row: (row["pr_auc"], row["f1_phishing"]), reverse=True)
    selected_name = comparison[0]["model"]
    selected_threshold = trained[selected_name][1]
    print(f"\nSelected model using validation PR-AUC: {selected_name}")

    # Refit selected estimator on train + validation, retaining the validation-derived threshold.
    final_train = pd.concat([train_df, val_df], ignore_index=True)
    final_vectorizer = build_vectorizer()
    x_final = final_vectorizer.fit_transform(final_train["text"])
    final_model = clone(candidate_models()[selected_name])
    final_model.fit(x_final, final_train["label"])

    x_test_final = final_vectorizer.transform(test_df["text"])
    test_prob = phishing_probabilities(final_model, x_test_final)
    test_metrics = metric_pack(y_test, test_prob, selected_threshold)

    print("\n========== FINAL HELD-OUT TEST RESULTS ==========")
    print(json.dumps(test_metrics, indent=2))
    print("\nClassification report (0=legitimate, 1=phishing):")
    print(classification_report(
        y_test, (test_prob >= selected_threshold).astype(int),
        labels=[0, 1], target_names=["Legitimate", "Phishing"], zero_division=0
    ))

    # Save only after training/evaluation completes successfully.
    joblib.dump(final_model, MODEL_PATH)
    joblib.dump(final_vectorizer, VECTORIZER_PATH)
    metadata = {
        "model_name": selected_name,
        "positive_class": 1,
        "threshold": selected_threshold,
        "split_method": split_method,
        "selected_by": "validation PR-AUC, F1 tie-break",
        "validation_model_comparison": comparison,
        "held_out_test_metrics": test_metrics,
        "dataset_rows": int(len(df)),
        "train_rows": int(len(train_df)),
        "validation_rows": int(len(val_df)),
        "test_rows": int(len(test_df)),
        "feature_method": "word TF-IDF (1,2) + character TF-IDF (3,5)",
        "random_state": RANDOM_STATE,
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    pd.DataFrame(comparison).to_csv(ROOT / "model_comparison_results.csv", index=False)
    print(f"\nSaved: {MODEL_PATH.name}, {VECTORIZER_PATH.name}, {METADATA_PATH.name}")
    print("Reminder: report the held-out test metrics, not the validation metrics.")


if __name__ == "__main__":
    main()
