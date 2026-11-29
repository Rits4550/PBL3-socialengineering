from pathlib import Path
import joblib
ROOT=Path(__file__).resolve().parent
class ModelUnavailableError(RuntimeError):pass
class EmailMLDetector:
 def __init__(self):
  mp,vp=ROOT/"model.joblib",ROOT/"vectorizer.joblib"
  if not mp.exists() or not vp.exists():raise ModelUnavailableError("Trained artifacts missing. Place MAEJOR CSV at data/meajor/meajor_cleaned_preprocessed.csv and run python preprocess.py, or copy model.joblib and vectorizer.joblib into project root.")
  self.model,self.vectorizer=joblib.load(mp),joblib.load(vp)
  if not hasattr(self.model,"predict_proba"):raise ModelUnavailableError("Saved model must support predict_proba.")
 def predict_phishing_probability(self,text):
  p=self.model.predict_proba(self.vectorizer.transform([text]))[0];classes=list(self.model.classes_)
  if 1 not in classes:raise ModelUnavailableError("Phishing class label 1 is missing.")
  return float(p[classes.index(1)])
