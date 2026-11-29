import json
from pathlib import Path

import pandas as pd
import streamlit as st
from context_learning import learn_profile
from gmail_client import GmailClient
from ml_detector import EmailMLDetector, ModelUnavailableError
from risk_engine import analyze_email
from storage import load_profile, save_profile, profile_summary

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="ContextShield", page_icon="🛡️", layout="wide")
st.title("🛡️ ContextShield")
st.caption("Local-first, context-aware phishing detection for Gmail")

if "profile" not in st.session_state:
    st.session_state.profile = load_profile()
if "last_analysis" not in st.session_state:
    st.session_state.last_analysis = None

profile = st.session_state.profile
summary = profile_summary(profile)
metadata_path = ROOT / "model_metadata.json"
model_ready = (ROOT / "model.joblib").exists() and (ROOT / "vectorizer.joblib").exists()
metadata = {}
if metadata_path.exists():
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        metadata = {}

with st.sidebar:
    st.header("Workspace")
    st.info("Email processing and derived profile stay on this computer.")
    st.write("Learning window: **90 days**")
    st.write("Provider: **Gmail**")
    st.write("Profile: data/user_context.json")
    if model_ready:
        st.success(f"ML model ready: {metadata.get('model_name', 'trained classifier')}")
    else:
        st.warning("ML model not trained yet.")
    if st.button("Reload profile"):
        st.session_state.profile = load_profile()
        st.rerun()

tabs = st.tabs(["Overview", "Connect & Learn", "Analyze Email", "Learned Context", "Privacy & Setup"])

with tabs[0]:
    st.subheader("Protection overview")
    a, b, c, d = st.columns(4)
    a.metric("Emails learned", summary["emails_processed"])
    b.metric("Known senders", summary["known_senders"])
    c.metric("Organizations", summary["organizations"])
    d.metric("Activity signals", summary["activities"])
    if summary["emails_processed"]:
        st.success("Learned profile available.")
    else:
        st.warning("No profile yet. Connect Gmail and run initial learning.")
    if model_ready:
        st.success(f"Classifier ready: {metadata.get('model_name', 'trained model')}")
        if metadata.get("held_out_test_metrics"):
            metrics = metadata["held_out_test_metrics"]
            st.caption(
                f"Last held-out test — Precision: {metrics.get('precision_phishing', 'N/A')} | "
                f"Recall: {metrics.get('recall_phishing', 'N/A')} | "
                f"F1: {metrics.get('f1_phishing', 'N/A')} | PR-AUC: {metrics.get('pr_auc', 'N/A')}"
            )
    else:
        st.warning("Train the ML classifier before analyzing emails. See Privacy & Setup.")
    st.markdown(
        "**Workflow**\n"
        "1. Train and compare Logistic Regression, SVM, Naive Bayes and XGBoost.\n"
        "2. Authorize read-only Gmail access.\n"
        "3. Learn sender, organization, topic and activity patterns from the last 90 days.\n"
        "4. Analyze fetched or pasted emails using ML and learned context."
    )
    st.caption("A familiar sender or organization is not proof that a message is safe.")

with tabs[1]:
    st.subheader("Connect Gmail")
    credentials = st.text_input("OAuth Desktop client JSON path", value="credentials.json")
    left, right = st.columns(2)
    if left.button("Connect Gmail", type="primary"):
        try:
            client = GmailClient(credentials)
            client.authenticate()
            st.session_state.gmail_client = client
            st.session_state.oauth_credentials_path = credentials
            st.success("Gmail authorization completed.")
        except Exception as exc:
            st.error(f"Gmail connection failed: {exc}")
    if right.button("Delete saved Gmail token"):
        GmailClient.delete_saved_token()
        st.session_state.pop("gmail_client", None)
        st.success("Local OAuth token deleted.")
    st.divider()
    limit = st.number_input("Maximum messages to scan", min_value=50, max_value=5000, value=1000, step=50)
    st.write("The scan uses messages from the last 90 days and excludes Spam and Trash.")
    if st.button("Learn from my last 3 months of Gmail", type="primary", use_container_width=True):
        try:
            client = st.session_state.get("gmail_client") or GmailClient(credentials)
            client.authenticate()
            with st.spinner("Fetching and learning locally..."):
                messages = client.fetch_recent_messages(int(limit))
                learned = learn_profile(messages)
                save_profile(learned)
                st.session_state.profile = learned
            st.success(f"Learning complete: {learned['learning_metadata']['emails_processed']} messages processed.")
            st.rerun()
        except Exception as exc:
            st.error(f"Learning failed: {exc}")

with tabs[2]:
    st.subheader("Analyze an email")
    if not model_ready:
        st.error(
            "The trained ML model is not available. Put the prepared MAEJOR CSV at "
            "data/meajor/meajor_cleaned_preprocessed.csv and run python preprocess.py."
        )
    st.markdown("#### Analyze a message from Gmail")
    if st.button("Load latest 30 Gmail messages"):
        try:
            credentials_path = st.session_state.get("oauth_credentials_path", "credentials.json")
            client = st.session_state.get("gmail_client") or GmailClient(credentials_path)
            client.authenticate()
            st.session_state.gmail_client = client
            st.session_state.gmail_messages = client.fetch_recent_messages(30)
            st.success(f"Loaded {len(st.session_state.gmail_messages)} messages.")
        except Exception as exc:
            st.error(f"Could not load Gmail messages: {exc}")
    gmail_messages = st.session_state.get("gmail_messages", [])
    if gmail_messages:
        options = {
            f"{m.get('date', '')} | {m.get('sender', '')} | {m.get('subject', '(no subject)')}": m
            for m in gmail_messages
        }
        selected_label = st.selectbox("Choose a fetched email", list(options.keys()))
        if st.button("Analyze selected Gmail message", type="primary", disabled=not model_ready):
            selected = options[selected_label]
            try:
                detector = EmailMLDetector()
                email_text = selected.get("subject", "") + "\n" + selected.get("body", "")
                probability = detector.predict_phishing_probability(email_text)
                st.session_state.last_analysis = analyze_email(
                    selected.get("subject", ""), selected.get("body", ""),
                    selected.get("sender", ""), profile, probability,
                    selected.get("authentication_results", "")
                )
            except Exception as exc:
                st.error(f"Analysis failed: {exc}")
    st.divider()
    st.markdown("#### Or paste an email")
    subject = st.text_input("Subject", key="analysis_subject")
    sender = st.text_input("Sender address", placeholder="sender@example.com", key="analysis_sender")
    body = st.text_area("Email body", height=220, key="analysis_body")
    if st.button("Analyze email", type="primary", disabled=not model_ready):
        if not (subject.strip() or body.strip()):
            st.warning("Enter an email subject or body.")
        else:
            try:
                detector = EmailMLDetector()
                probability = detector.predict_phishing_probability(subject + "\n" + body)
                st.session_state.last_analysis = analyze_email(subject, body, sender, profile, probability)
            except (ModelUnavailableError, ValueError) as exc:
                st.error(str(exc))
            except Exception as exc:
                st.error(f"Analysis failed: {exc}")
    result = st.session_state.last_analysis
    if result:
        st.divider()
        if result["risk_level"] == "HIGH":
            st.error(f"🚨 HIGH RISK — {result['combined_score']}/100")
        elif result["risk_level"] == "MEDIUM":
            st.warning(f"⚠️ MEDIUM RISK — {result['combined_score']}/100")
        else:
            st.success(f"LOW RISK — {result['combined_score']}/100")
        a, b, c = st.columns(3)
        a.metric("ML phishing probability", f"{result['ml_probability']:.1f}%")
        b.metric("Context risk", f"{result['context_score']:.1f}/100")
        c.metric("Combined score", f"{result['combined_score']:.1f}/100")
        st.markdown("**Evidence and reasons**")
        for reason in result["reasons"]:
            st.write("• " + reason)
        st.info(result["recommendation"])
        st.caption("Decision-support prototype only; a low score is not a guarantee of safety.")

with tabs[3]:
    st.subheader("Automatically learned context")
    if not summary["emails_processed"]:
        st.info("Connect Gmail and run learning to populate this view.")
    else:
        st.caption("Confidence values are heuristic evidence scores, not calibrated probabilities.")
        left, right = st.columns(2)
        with left:
            st.markdown("#### Recurring senders")
            st.dataframe(pd.DataFrame(profile.get("known_senders", [])), use_container_width=True, hide_index=True)
            st.markdown("#### Organizations / domains")
            st.dataframe(pd.DataFrame(profile.get("organizations", [])), use_container_width=True, hide_index=True)
        with right:
            st.markdown("#### Communication topics")
            st.dataframe(pd.DataFrame(profile.get("communication_topics", [])), use_container_width=True, hide_index=True)
            st.markdown("#### Recent activity signals")
            st.dataframe(pd.DataFrame(profile.get("recent_activities", [])), use_container_width=True, hide_index=True)
        with st.expander("View profile JSON"):
            st.json(profile)
        if st.button("Delete learned profile"):
            save_profile({})
            st.session_state.profile = {}
            st.success("Profile deleted.")
            st.rerun()

with tabs[4]:
    st.subheader("Setup and privacy")
    st.markdown("""
**1. Install and train**
- Put the prepared MAEJOR CSV at data/meajor/meajor_cleaned_preprocessed.csv.
- Run pip install -r requirements.txt.
- Run python preprocess.py. It compares Logistic Regression, calibrated Linear SVM, Complement Naive Bayes and XGBoost, then saves the selected model and metrics.

**2. Google OAuth setup**
1. In Google Cloud Console, create/select a project and enable Gmail API.
2. Configure the OAuth consent screen and add your Google account as a test user.
3. Create an OAuth Client ID of type **Desktop app**.
4. Download the JSON as credentials.json in the repository root.
5. Click Connect Gmail and complete Google's consent flow.

**Privacy**
- Only Gmail read-only OAuth scope is requested.
- Email bodies are processed in memory; the profile JSON stores derived signals, not full messages.
- OAuth token and credentials remain local and are Git-ignored.
- Use a dedicated test account. Revoke access in Google Account settings when finished.

**Limitations**
- Learning is limited to the last 90 days and configured message cap.
- Sender frequency is not authentication or proof of trust.
- Topic/activity extraction uses explainable phrase matching; optional spaCy enriches organization extraction.
- Gmail OAuth verification may be required before public distribution.
- Dataset and trained artifacts are local; training is required before email analysis.
""")
