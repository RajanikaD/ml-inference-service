from __future__ import annotations

import os
import joblib
import numpy as np
from dataclasses import dataclass

MODEL_PATH = os.getenv("MODEL_PATH", ".model/model.joblib")
MODEL_VERSION = os.getenv("MODEL_VERSION", "dev-0.1.0")

@dataclass
class ModelBundle:
    model: object
    version: str

def _sigmoid(x: float) -> float:
    return float(1.0 / (1.0 + np.exp(-x)))

class FallbackLinearModel:
    """
    Tiny deterministic model so the service always works even without a trained artifact.
    score = sigmoid(w·x + b)
    """
    def __init__(self):
        self.w = None
        self.b = -0.25

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        if X.ndim != 2:
            raise ValueError("X must be 2D")
        if self.w is None or len(self.w) != X.shape[1]:
            self.w = np.linspace(0.05, 0.15, X.shape[1])
        logits = X @ self.w + self.b
        probs = np.vectorize(_sigmoid)(logits)
        probs2 = np.stack([1.0 - probs, probs], axis=1)
        return probs2

def load_model_bundle() -> ModelBundle:
    if os.path.exists(MODEL_PATH):
        model = joblib.load(MODEL_PATH)
        return ModelBundle(model=model, version=MODEL_VERSION)
    return ModelBundle(model=FallbackLinearModel(), version=MODEL_VERSION)