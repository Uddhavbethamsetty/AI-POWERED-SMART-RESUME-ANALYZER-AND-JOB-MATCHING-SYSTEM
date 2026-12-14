"""Resume category classification module using trained TF-IDF + ML classifier."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

import joblib
import numpy as np

import config
from modules.nlp_processor import preprocess_for_nlp


class ResumeClassifier:
    """Loads locally trained TF-IDF vectorizer and ML classifier for category prediction."""

    def __init__(
        self,
        classifier_path: Path = config.CLASSIFIER_PATH,
        vectorizer_path: Path = config.VECTORIZER_PATH,
        metrics_path: Path = config.METRICS_PATH,
    ) -> None:
        self.classifier_path = Path(classifier_path)
        self.vectorizer_path = Path(vectorizer_path)
        self.metrics_path = Path(metrics_path)
        self._model = None
        self._vectorizer = None
        self._metrics: Optional[Dict[str, object]] = None

    def load(self) -> None:
        """Load trained classifier and vectorizer from disk if not already loaded."""
        if self._model is not None and self._vectorizer is not None:
            return
        if not self.classifier_path.exists() or not self.vectorizer_path.exists():
            raise FileNotFoundError(
                "Trained model artifacts not found. Run 'python train_model.py' first."
            )
        self._model = joblib.load(self.classifier_path)
        self._vectorizer = joblib.load(self.vectorizer_path)

    def predict(self, text: str, top_k: int = 5) -> Dict[str, object]:
        """Predict the primary resume category and top-k category confidence scores."""
        self.load()
        cleaned = preprocess_for_nlp(text)
        if not cleaned:
            return {
                "predicted_category": "UNKNOWN",
                "confidence": 0.0,
                "top_predictions": [],
            }

        features = self._vectorizer.transform([cleaned])
        predicted = str(self._model.predict(features)[0])

        top_predictions: List[Dict[str, object]] = []
        confidence = 0.0

        if hasattr(self._model, "predict_proba"):
            probs = self._model.predict_proba(features)[0]
            classes = self._model.classes_
            ranked_idx = np.argsort(probs)[::-1][:top_k]
            for idx in ranked_idx:
                top_predictions.append(
                    {
                        "category": str(classes[idx]),
                        "probability": round(float(probs[idx]) * 100, 2),
                    }
                )
            confidence = round(float(np.max(probs)) * 100, 2)
        else:
            top_predictions.append({"category": predicted, "probability": 100.0})
            confidence = 100.0

        return {
            "predicted_category": predicted,
            "confidence": confidence,
            "top_predictions": top_predictions,
        }

    def get_evaluation_metrics(self) -> Dict[str, object]:
        """Return stored model evaluation metrics (accuracy, precision, recall, F1, confusion matrix)."""
        if self._metrics is not None:
            return self._metrics
        if not self.metrics_path.exists():
            return {}
        with self.metrics_path.open("r", encoding="utf-8") as f:
            self._metrics = json.load(f)
        return self._metrics


_DEFAULT_CLASSIFIER = ResumeClassifier()


def predict_resume_category(text: str, top_k: int = 5) -> Dict[str, object]:
    """Convenience wrapper using the default loaded ResumeClassifier."""
    return _DEFAULT_CLASSIFIER.predict(text, top_k=top_k)


def get_model_metrics() -> Dict[str, object]:
    """Return evaluation metrics dictionary from disk."""
    return _DEFAULT_CLASSIFIER.get_evaluation_metrics()
