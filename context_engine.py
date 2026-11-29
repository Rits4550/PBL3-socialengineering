
import joblib
from pathlib import Path

# Find the project directory
BASE_DIR = Path(__file__).resolve().parent

# Load the existing trained model
model = joblib.load(BASE_DIR / "model.joblib")

# Load the existing TF-IDF vectorizer
vectorizer = joblib.load(BASE_DIR / "vectorizer.joblib")


# Function to analyse an email using the ML model
def get_ml_prediction(email_text):

    # Convert email text into TF-IDF features
    email_vector = vectorizer.transform([email_text])

    # Get prediction probabilities
    probabilities = model.predict_proba(email_vector)[0]

    # Find the probability corresponding to phishing (label 1)
    phishing_index = list(model.classes_).index(1)

    phishing_probability = probabilities[phishing_index]

    return phishing_probability


# Test the function
if __name__ == "__main__":

    sample_email = """
    Subject: Urgent Account Verification

    Your account will be suspended.
    Click here to verify your details immediately.
    """

    probability = get_ml_prediction(sample_email)

    print("ML Phishing Probability:", round(probability * 100, 2), "%")


# USER CONTEXT PROFILE

user_profile = {
    "known_organizations": [
        "Amazon",
        "Google",
        "Microsoft"
    ],

    "expected_communications": [
        "order delivery",
        "account notification"
    ],

    "known_senders": [
        "support@amazon.com",
        "security@google.com"
    ],

    "recent_activities": [
        "recent online purchase",
        "Google account login"
    ]
}


# Display user context
def display_user_context(profile):

    print("\n===== USER CONTEXT =====")

    print("Known organizations:",
          profile["known_organizations"])

    print("Expected communications:",
          profile["expected_communications"])

    print("Known senders:",
          profile["known_senders"])

    print("Recent activities:",
          profile["recent_activities"])


if __name__ == "__main__":

    display_user_context(user_profile)

def analyze_context(email_text, sender_email, profile):

    email_lower = email_text.lower()
    sender_lower = sender_email.lower()

    context_score = 0
    reasons = []

    # 1. Check whether the sender is known
    if sender_lower in [
        sender.lower()
        for sender in profile["known_senders"]
    ]:
        reasons.append("Sender matches a known sender.")
    else:
        context_score += 20
        reasons.append("Sender is not in the user's known sender list.")

    # 2. Check whether the email mentions a known organization
    known_org_found = any(
        org.lower() in email_lower
        for org in profile["known_organizations"]
    )

    if known_org_found:
        reasons.append("Email mentions an organization known to the user.")
    else:
        context_score += 15
        reasons.append("Email does not mention a known organization.")

    # 3. Check whether the topic matches expected communications
    expected_topic_found = any(
        topic.lower() in email_lower
        for topic in profile["expected_communications"]
    )

    if expected_topic_found:
        reasons.append("Email topic matches an expected communication.")
    else:
        context_score += 15
        reasons.append("Email topic does not match expected communications.")

    return {
        "context_score": min(context_score, 100),
        "reasons": reasons
    }
context_result = analyze_context(
        sample_email,
        "unknown@example.com",
        user_profile
    )

print("\n===== CONTEXT ANALYSIS =====")
print("Context Risk Score:",
    context_result["context_score"])

for reason in context_result["reasons"]:
    print("-", reason)


def calculate_combined_risk(ml_probability, context_score):

    ml_score = ml_probability * 100

    # Prototype weighting: ML 80%, context 20%
    combined_score = (
        0.80 * ml_score +
        0.20 * context_score
    )

    if combined_score >= 70:
        risk_level = "HIGH"
    elif combined_score >= 40:
        risk_level = "MEDIUM"
    else:
        risk_level = "LOW"

    return {
        "combined_score": round(combined_score, 2),
        "risk_level": risk_level
    }
final_result = calculate_combined_risk(
    probability,
    context_result["context_score"]
    )

print("\n===== FINAL RISK ASSESSMENT =====")
print("Combined Risk Score:",
    final_result["combined_score"], "%")
print("Risk Level:",
    final_result["risk_level"])