import pandas as pd
from sklearn.preprocessing import StandardScaler
from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix

import time

from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.linear_model import LogisticRegression

# Load dataset
df = pd.read_csv("data/meajor/meajor_cleaned_preprocessed.csv")

# Remove rows without labels
df = df.dropna(subset=["label"])

# Fill missing text fields
df["subject"] = df["subject"].fillna("")
df["body"] = df["body"].fillna("")

# Combine subject and body
df["text"] = df["subject"] + " " + df["body"]

# Separate training and testing sources
train_df = df[df["source"].isin(["trec6", "trec7"])]
test_df = df[df["source"] == "trec5"]

print("Training emails:", len(train_df))
print("Testing emails:", len(test_df))
print("\nTraining label distribution:")
print(train_df["label"].value_counts())

print("\nTesting label distribution:")
print(test_df["label"].value_counts())

# Separate text and labels
X_train = train_df["text"]
y_train = train_df["label"]

X_test = test_df["text"]
y_test = test_df["label"]

# Create TF-IDF vectorizer
vectorizer = TfidfVectorizer(
    max_features=50000,
    ngram_range=(1, 2)
)

# Learn vocabulary from training data only
X_train_tfidf = vectorizer.fit_transform(X_train)

# Transform test data using the same vocabulary
X_test_tfidf = vectorizer.transform(X_test)

print("\nTF-IDF transformation completed!")
print("Training matrix:", X_train_tfidf.shape)
print("Testing matrix:", X_test_tfidf.shape)

#test+metadata evaluation 
# ==========================================
# EXPERIMENT: TEXT + METADATA
# ==========================================

metadata_columns = [
    "url_count",
    "url_length_max",
    "url_length_avg",
    "url_subdom_max",
    "url_subdom_avg",
    "attachment_count",
    "has_attachments"
]

# Extract metadata from the same train and test datasets
train_metadata = (
    train_df[metadata_columns]
    .apply(pd.to_numeric, errors="coerce")
    .fillna(0)
    .astype("float32")
)

test_metadata = (
    test_df[metadata_columns]
    .apply(pd.to_numeric, errors="coerce")
    .fillna(0)
    .astype("float32")
)


scaler = StandardScaler()

train_metadata_scaled = scaler.fit_transform(train_metadata)
test_metadata_scaled = scaler.transform(test_metadata)
# Convert metadata into sparse matrices
X_train_metadata = csr_matrix(train_metadata_scaled)
X_test_metadata = csr_matrix(test_metadata_scaled)

# Combine text and metadata features
X_train_combined = hstack([
    X_train_tfidf,
    X_train_metadata
])

X_test_combined = hstack([
    X_test_tfidf,
    X_test_metadata
])


from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix
)

# 1. Define all models
models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        random_state=42
    ),

    "SVM": SVC(
        kernel="linear",
        random_state=42
    ),

    "Decision Tree": DecisionTreeClassifier(
        max_depth=30,
        min_samples_leaf=2,
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        max_depth=30,
        min_samples_leaf=2,
        n_jobs=-1,
        random_state=42
    ),

    "XGBoost": XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
        n_jobs=-1,
        random_state=42
    )
}

# 2. Store results
results = []

# 3. Train and evaluate each model
for name, model in models.items():

    print(f"\nTraining {name}...")

    start_time = time.time()

    # Train
    model.fit(X_train_tfidf, y_train)

    # Predict
    y_pred = model.predict(X_test_tfidf)

    # Get scores for ROC-AUC
    if hasattr(model, "predict_proba"):
        y_scores = model.predict_proba(X_test_tfidf)[:, 1]
    else:
        y_scores = model.decision_function(X_test_tfidf)

    # Evaluation
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    auc = roc_auc_score(y_test, y_scores)

    training_time = time.time() - start_time

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "ROC-AUC": auc,
        "Training Time (sec)": training_time
    })

    print(f"{name} completed.")
    print(classification_report(
        y_test,
        y_pred,
        target_names=["Legitimate", "Phishing"],
        zero_division=0
    ))

    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))


# 4. Create comparison table
results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="F1 Score",
    ascending=False
)

print("\n========== MODEL COMPARISON ==========")
print(results_df.to_string(index=False))

# 5. Save comparison results
results_df.to_csv("model_comparison_results.csv", index=False)

print("\nResults saved to model_comparison_results.csv")


# Train the combined model
combined_model = LogisticRegression(max_iter=1000)

combined_model.fit(X_train_combined, y_train)

# Predictions
combined_predictions = combined_model.predict(X_test_combined)

# Evaluate
print("\n===== TEXT + METADATA RESULTS =====")

print("Accuracy:",
      accuracy_score(y_test, combined_predictions))

print("Precision:",
      precision_score(y_test, combined_predictions))

print("Recall:",
      recall_score(y_test, combined_predictions))

print("F1 Score:",
      f1_score(y_test, combined_predictions))

# Train Logistic Regression
model = LogisticRegression(max_iter=1000)
model.fit(X_train_tfidf, y_train)

print("\nModel training completed!")

# Make predictions
y_pred = model.predict(X_test_tfidf)

# Evaluate model
print("\nSOURCE-HELD-OUT EVALUATION RESULTS")
print("----------------------------------")

print("Accuracy:", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred))
print("Recall:", recall_score(y_test, y_pred))
print("F1 Score:", f1_score(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=["Legitimate", "Phishing"]
))

print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# STEP 1: Create a results dataframe

results = test_df[["source", "subject", "body", "text", "label"]].copy()

# Add model predictions
results["predicted_label"] = y_pred

# Add phishing probability
results["phishing_probability"] = model.predict_proba(
    X_test_tfidf
)[:, 1]

# STEP 2: Identify incorrect predictions

results["error_type"] = "Correct"

# False positives
results.loc[
    (results["label"] == 0) & (results["predicted_label"] == 1),
    "error_type"
] = "False Positive"

# False negatives
results.loc[
    (results["label"] == 1) & (results["predicted_label"] == 0),
    "error_type"
] = "False Negative"

# STEP 3: Extract errors
errors = results[results["error_type"] != "Correct"]

print("\nERROR ANALYSIS")
print(errors["error_type"].value_counts())

# STEP 4: Save errors
errors.to_csv(
    "data/error_analysis_trec5.csv",
    index=False
)

print("\nError analysis saved successfully!")

# STEP 5: Inspect sample mistakes

for error_type in ["False Positive", "False Negative"]:

    sample = errors[
        errors["error_type"] == error_type
    ].sample(n=10, random_state=42)

    print(f"\n\n{'='*60}")
    print(error_type.upper(), "EXAMPLES")
    print('='*60)

    for index, row in sample.iterrows():

        print("\nSubject:", row["subject"])

        # Display only the first 400 characters
        body = str(row["body"]).replace("\n", " ")
        print("Body:", body[:400])

        print("Actual label:", row["label"])
        print("Predicted label:", row["predicted_label"])
        print("Phishing probability:", round(
            row["phishing_probability"], 4
        ))
        print("-" * 60)

# INVESTIGATE TEXT OBFUSCATION

import re

obfuscation_patterns = [
    r'\b[A-Za-z]*[0-9][A-Za-z0-9]*\b',
    r'[A-Za-z][._-][A-Za-z]',
    r'[A-Za-z]+[!@$][A-Za-z]+'
]

for pattern in obfuscation_patterns:
    count = errors["body"].astype(str).str.contains(
        pattern, regex=True
    ).sum()

    print(f"Pattern: {pattern}")
    print(f"Matching error emails: {count}")
    print("-" * 40)

patterns = {
    "Digit inside word": r'\b[A-Za-z]*[0-9][A-Za-z0-9]*\b',
    "Punctuation between letters": r'[A-Za-z][._-][A-Za-z]',
    "Symbols between letters": r'[A-Za-z]+[!@$][A-Za-z]+'
}

for name, pattern in patterns.items():

    matches = errors["body"].fillna("").astype(str).str.contains(
        pattern, regex=True
    )

    summary = (
        errors.assign(has_pattern=matches)
        .groupby("error_type")["has_pattern"]
        .agg(["sum", "count", "mean"])
    )

    summary["percentage"] = summary["mean"] * 100

    print("\n", name)
    print(summary[["sum", "count", "percentage"]].round(2))

    symbol_pattern = r'[A-Za-z][!@$|][A-Za-z]'

fn_symbol_emails = errors[
    (errors["error_type"] == "False Negative") &
    (errors["body"].fillna("").str.contains(
        symbol_pattern, regex=True
    ))
]

print("False negatives with special symbols:",
      len(fn_symbol_emails))

for _, row in fn_symbol_emails.head(10).iterrows():
    print("\nSubject:", row["subject"])
    print("Body:", row["body"][:300])
    print("Phishing probability:", row["phishing_probability"])