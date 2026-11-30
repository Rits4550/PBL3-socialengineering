"""Train and compare three binary phishing text classifiers."""
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import ComplementNB
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score, average_precision_score, classification_report,
    confusion_matrix, f1_score, precision_recall_curve, precision_score,
    recall_score, roc_auc_score,
)
<<<<<<< HEAD

=======
>>>>>>> ecb0fa0ec0fe1ab5cde2fd2a2e3d0e6f632167c1

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "meajor" / "meajor_cleaned_preprocessed.csv"
MODEL_PATH = ROOT / "model.joblib"
VECTORIZER_PATH = ROOT / "vectorizer.joblib"
METADATA_PATH = ROOT / "model_metadata.json"
RESULTS_PATH = ROOT / "model_comparison_results.csv"
RANDOM_STATE = 42


def normalize_labels(labels):
    """Class 0 = legitimate; class 1 = phishing. Unknown labels stop training."""
    aliases = {
        "0": 0, "legitimate": 0, "ham": 0, "benign": 0, "safe": 0, "normal": 0,
        "1": 1, "phishing": 1, "phish": 1, "spam": 1, "malicious": 1, "fraud": 1,
    }
    normalized, unknown = [], set()
    for value in labels:
        if pd.isna(value):
            normalized.append(np.nan)
            continue
        key = str(value).strip().lower()
        if key in aliases:
            normalized.append(aliases[key])
            continue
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
            ". Check dataset label definitions and update normalize_labels(); do not guess."
        )
    return pd.Series(normalized, index=labels.index, dtype="int64")


def load_dataset(path=DATA_PATH):
    if not Path(path).exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}\n"
            "Place the cleaned MAEJOR CSV at data/meajor/meajor_cleaned_preprocessed.csv."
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
        raise ValueError(f"Need at least 5 examples per class; found {counts.to_dict()}")
    return df.reset_index(drop=True)


def split_dataset(df):
    """Use TREC5 as external holdout if source labels support it; otherwise stratify."""
    if "source" in df.columns:
        source = df["source"].astype(str).str.lower().str.strip()
        train_mask, test_mask = source.isin(["trec6", "trec7"]), source.eq("trec5")
        if train_mask.sum() and test_mask.sum():
            pool, test = df.loc[train_mask].copy(), df.loc[test_mask].copy()
            if pool["label"].nunique() == 2 and test["label"].nunique() == 2:
                train, val = train_test_split(
                    pool, test_size=0.2, random_state=RANDOM_STATE, stratify=pool["label"]
                )
                print("Split: TREC6+TREC7 train/validation; untouched TREC5 test.")
                return train.copy(), val.copy(), test.copy(), "source_holdout_trec5"
    pool, test = train_test_split(
        df, test_size=0.2, random_state=RANDOM_STATE, stratify=df["label"]
    )
    train, val = train_test_split(
        pool, test_size=0.2, random_state=RANDOM_STATE, stratify=pool["label"]
    )
    print("Split: stratified random train/validation/test.")
    return train.copy(), val.copy(), test.copy(), "stratified_random"


def build_vectorizer():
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


def candidate_models(y_train):
    """Return the three selected text-classification baselines."""
    return {
        "Logistic Regression": LogisticRegression(
            C=2.0, max_iter=2000, class_weight="balanced",
            solver="liblinear", random_state=RANDOM_STATE
        ),
        "SVM Classifier (calibrated LinearSVC)": CalibratedClassifierCV(
            estimator=LinearSVC(C=1.0, class_weight="balanced", random_state=RANDOM_STATE),
            method="sigmoid", cv=3
        ),
        "Complement Naive Bayes": ComplementNB(alpha=0.5),
<<<<<<< HEAD
        
=======
>>>>>>> ecb0fa0ec0fe1ab5cde2fd2a2e3d0e6f632167c1
    }

def phishing_probabilities(model, matrix):
    classes = list(model.classes_)
    if 1 not in classes:
        raise ValueError("Training did not produce phishing class 1.")
    return model.predict_proba(matrix)[:, classes.index(1)]


def select_threshold(y_true, probabilities):
    precision, recall, thresholds = precision_recall_curve(y_true, probabilities)
    if not len(thresholds):
        return 0.5
    p, r = precision[:-1], recall[:-1]
    f1 = np.divide(2 * p * r, p + r, out=np.zeros_like(p), where=(p + r) > 0)
    return float(np.clip(thresholds[int(np.argmax(f1))], 0.05, 0.95))



def metric_pack(y_true, probabilities, threshold):
<<<<<<< HEAD
    # Convert inputs into NumPy arrays
    y_true = np.asarray(y_true, dtype=int)
    probabilities = np.asarray(probabilities, dtype=float)

    # Apply classification threshold
=======
    probabilities = np.asarray(probabilities, dtype=float)
    y_true = np.asarray(y_true, dtype=int)
>>>>>>> ecb0fa0ec0fe1ab5cde2fd2a2e3d0e6f632167c1
    predicted = (probabilities >= threshold).astype(int)

    return {
        "threshold": round(float(threshold), 4),
        "accuracy": round(float(accuracy_score(y_true, predicted)), 4),
        "precision_phishing": round(
            float(precision_score(y_true, predicted, zero_division=0)), 4
        ),
        "recall_phishing": round(
            float(recall_score(y_true, predicted, zero_division=0)), 4
        ),
        "f1_phishing": round(
            float(f1_score(y_true, predicted, zero_division=0)), 4
        ),
        "pr_auc": round(
            float(average_precision_score(y_true, probabilities)), 4
        ),
        "roc_auc": round(
            float(roc_auc_score(y_true, probabilities)), 4
        ),
        "confusion_matrix": confusion_matrix(
            y_true, predicted, labels=[0, 1]
        ).tolist(),
    }



def main():
    df = load_dataset()
    print(f"Dataset rows: {len(df)}")
    print("Labels (0=legitimate, 1=phishing):\n" + df["label"].value_counts().sort_index().to_string())
    train_df, val_df, test_df, split_method = split_dataset(df)
    print(f"Train: {len(train_df)} | Validation: {len(val_df)} | Test: {len(test_df)}")

    vectorizer = build_vectorizer()
    x_train = vectorizer.fit_transform(train_df["text"])
    x_val = vectorizer.transform(val_df["text"])
    y_train, y_val = train_df["label"], val_df["label"]
    print(f"TF-IDF matrix: train={x_train.shape}, validation={x_val.shape}")

    models = candidate_models(y_train)
    comparison, fitted = [], {}
    for name, estimator in models.items():
        print(f"\nTraining {name}...")
        started = time.time()
        model = clone(estimator)
        model.fit(x_train, y_train)
        val_prob = phishing_probabilities(model, x_val)
        threshold = select_threshold(y_val, val_prob)
        metrics = metric_pack(y_val, val_prob, threshold)
        metrics.update({"model": name, "validation_seconds": round(time.time() - started, 2)})
        comparison.append(metrics)
        fitted[name] = (model, threshold)
        print(
            f"Validation: PR-AUC={metrics['pr_auc']:.4f} | F1={metrics['f1_phishing']:.4f} | "
            f"Precision={metrics['precision_phishing']:.4f} | Recall={metrics['recall_phishing']:.4f} | "
            f"threshold={threshold:.3f}"
        )

    comparison.sort(key=lambda row: (row["pr_auc"], row["f1_phishing"]), reverse=True)
    selected_name = comparison[0]["model"]
    selected_threshold = fitted[selected_name][1]
    print(f"\nSelected using validation PR-AUC: {selected_name}")

    final_train = pd.concat([train_df, val_df], ignore_index=True)
    final_vectorizer = build_vectorizer()
    x_final = final_vectorizer.fit_transform(final_train["text"])
    final_model = clone(models[selected_name])
    final_model.fit(x_final, final_train["label"])
    x_test = final_vectorizer.transform(test_df["text"])
    test_prob = phishing_probabilities(final_model, x_test)
    test_metrics = metric_pack(test_df["label"], test_prob, selected_threshold)

    print("\n========== FINAL HELD-OUT TEST RESULTS ==========")
    print(json.dumps(test_metrics, indent=2))
    print(classification_report(
        test_df["label"], (test_prob >= selected_threshold).astype(int),
        labels=[0, 1], target_names=["Legitimate", "Phishing"], zero_division=0
    ))

    joblib.dump(final_model, MODEL_PATH)
    joblib.dump(final_vectorizer, VECTORIZER_PATH)
    metadata = {
        "model_name": selected_name, "positive_class": 1,
        "threshold": selected_threshold, "split_method": split_method,
        "selected_by": "validation PR-AUC; phishing F1 tie-break",
        "validation_model_comparison": comparison, "held_out_test_metrics": test_metrics,
        "dataset_rows": int(len(df)), "train_rows": int(len(train_df)),
        "validation_rows": int(len(val_df)), "test_rows": int(len(test_df)),
        "feature_method": "word TF-IDF (1-2 grams) + character TF-IDF (3-5 grams)",
        "random_state": RANDOM_STATE,
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    pd.DataFrame(comparison).to_csv(RESULTS_PATH, index=False)
    print(f"\nSaved {MODEL_PATH.name}, {VECTORIZER_PATH.name}, {METADATA_PATH.name}, {RESULTS_PATH.name}")


if __name__ == "__main__":
    main()
