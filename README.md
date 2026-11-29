# ContextShield — context-aware phishing detection

Local-first research prototype combining a text classifier with context learned from authorized Gmail history.

## V1 scope
- Gmail only; OAuth 2.0 read-only access.
- Learns from the last 90 days, with a configurable message cap.
- Local processing; derived context is stored in data/user_context.json.
- Streamlit UI for Gmail connection, learning, profile inspection and email analysis.
- Compares Logistic Regression, calibrated Linear SVM, Complement Naive Bayes and XGBoost.
- Selects by validation PR-AUC (phishing F1 as tie-break); held-out test is used only for final reporting.

## Install

Python 3.10–3.12 recommended.

    python -m venv .venv
    # Windows PowerShell: .venv\Scripts\Activate.ps1
    # macOS/Linux: source .venv/bin/activate
    python -m pip install --upgrade pip
    pip install -r requirements.txt

Optional spaCy model (organization extraction enhancement only):

    python -m spacy download en_core_web_sm

## Dataset and training

Place the prepared MAEJOR CSV at:

    data/meajor/meajor_cleaned_preprocessed.csv

Required columns: label, subject, body. Optional source column: if it contains TREC6, TREC7 and TREC5, TREC6+TREC7 are used for training/validation and TREC5 is held out for final testing.

Class mapping: 0/legitimate/ham/benign/safe/normal = legitimate; 1/phishing/phish/spam/malicious/fraud = phishing. Check the dataset documentation before training. Unknown labels deliberately stop the pipeline rather than being guessed.

Run:

    python preprocess.py

The trainer builds word and character TF-IDF features, compares all four classifiers, tunes the threshold on validation data, selects by validation PR-AUC with F1 tie-break, refits on train+validation and reports final held-out test metrics.

Generated local files: model.joblib, vectorizer.joblib, model_metadata.json, model_comparison_results.csv. These artifacts are required by the Streamlit analysis feature and are not committed to Git.

## Gmail OAuth setup

1. Create/select a Google Cloud project and enable Gmail API.
2. Configure the OAuth consent screen; add your Google account as a test user during development.
3. Create OAuth Client ID → Desktop app.
4. Save the downloaded client JSON in the project root as credentials.json. Never commit it.
5. Start Streamlit, click Connect Gmail and complete Google's browser consent flow.

Only https://www.googleapis.com/auth/gmail.readonly is requested. token.json is stored locally and Git-ignored. Google OAuth verification/security requirements may apply before public distribution.

## Run

After installing dependencies, training the model and setting up OAuth:

    streamlit run app.py

Open the local Streamlit URL, connect Gmail, run the 90-day learning scan, inspect learned context, then analyze a fetched Gmail message or pasted email.

## Tests

    python -m unittest test_ml_pipeline.py

## Privacy and limitations

- Email bodies are processed in memory and are not written to the profile JSON.
- The profile stores derived sender/domain observations, counts, dates, topics and activity evidence.
- OAuth credentials, token, profile and trained artifacts are local and Git-ignored.
- Use a dedicated test mailbox and revoke app access when finished.
- Familiarity/context is not authentication. A low score is not a guarantee of safety.
- Report performance from actual held-out dataset results; do not claim one model is best before comparing measured results.
