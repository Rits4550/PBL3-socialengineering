"""Load the selected trained classifier and score email text."""
import json
from pathlib import Path
import joblib

ROOT = Path(__file__).resolve().parent


class ModelUnavailableError(RuntimeError):
    pass


class EmailMLDetector:
    def __init__(self):
        model_path = ROOT / "model.joblib"
        vectorizer_path = ROOT / "vectorizer.joblib"
        metadata_path = ROOT / "model_metadata.json"
        if not model_path.exists() or not vectorizer_path.exists():
            raise ModelUnavailableError(
                "Trained model files are missing. Add the prepared MAEJOR CSV at "
                "data/meajor/meajor_cleaned_preprocessed.csv, then run python preprocess.py."
            )
        try:
            self.model = joblib.load(model_path)
            self.vectorizer = joblib.load(vectorizer_path)
        except Exception as exc:
            raise ModelUnavailableError(f"Could not load model artifacts: {exc}") from exc
        if not hasattr(self.model, "predict_proba"):
            raise ModelUnavailableError("Saved classifier has no predict_proba; retrain with current preprocess.py.")
        try:
            self.metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.exists() else {}
        except (OSError, json.JSONDecodeError):
            self.metadata = {}
        self.threshold = float(self.metadata.get("threshold", 0.5))
        self.model_name = self.metadata.get("model_name", type(self.model).__name__)

    def predict_phishing_probability(self, text):
        text = str(text or "").strip()
        if not text:
            raise ValueError("Email subject/body is empty.")
        features = self.vectorizer.transform([text])
        probabilities = self.model.predict_proba(features)[0]
        classes = list(self.model.classes_)
        if 1 not in classes:
            raise ModelUnavailableError("Phishing class label 1 is missing from the saved model.")
        return float(probabilities[classes.index(1)])

    def predict(self, text):
        probability = self.predict_phishing_probability(text)
        return {
            "phishing_probability": probability,
            "predicted_label": int(probability >= self.threshold),
            "threshold": self.threshold,
            "model_name": self.model_name,
        }
