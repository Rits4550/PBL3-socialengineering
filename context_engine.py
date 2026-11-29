"""Compatibility exports for the context-aware detection pipeline.

The previous script contained hard-coded sample user data and module-level demo
execution. Real profiles are now learned from authorized Gmail messages.
"""
from context_learning import learn_profile
from ml_detector import EmailMLDetector, ModelUnavailableError
from risk_engine import analyze_email
from storage import load_profile, save_profile

__all__ = [
    "learn_profile",
    "EmailMLDetector",
    "ModelUnavailableError",
    "analyze_email",
    "load_profile",
    "save_profile",
]
