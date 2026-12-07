"""Model loading, input validation and prediction."""
import json
import math
from dataclasses import dataclass
from datetime import datetime

import joblib
import pandas as pd

from .config import (CLASS_NAMES, FEATURES, FEATURE_NAMES, METADATA_PATH, MODEL_PATH)


class ModelNotFoundError(Exception):
    """Raised when the trained model file is missing or unreadable."""


@dataclass
class PredictionResult:
    prediction: int
    label: str
    probability: float  # model score for the positive (diabetic) class
    timestamp: str

    @property
    def is_diabetic(self):
        return self.prediction == 1


def validate_inputs(raw):
    """Validate raw strings. Returns (values: dict[str, float], errors: dict[str, str])."""
    values, errors = {}, {}
    for spec in FEATURES:
        text = str(raw.get(spec.key, "")).strip().replace(",", ".")
        if text == "":
            errors[spec.key] = "This field is required."
            continue
        try:
            number = float(text)
        except ValueError:
            errors[spec.key] = "Enter a number."
            continue
        if not math.isfinite(number):
            errors[spec.key] = "Enter a valid number."
        elif spec.integer and number != int(number):
            errors[spec.key] = "Enter a whole number."
        elif not spec.min <= number <= spec.max:
            errors[spec.key] = f"Must be between {spec.min:g} and {spec.max:g}."
        else:
            values[spec.key] = int(number) if spec.integer else number
    return values, errors


class DiabetesPredictor:
    def __init__(self):
        self.model = None
        self.metadata = {}

    @staticmethod
    def model_exists():
        return MODEL_PATH.exists()

    @property
    def is_loaded(self):
        return self.model is not None

    def load(self):
        if not MODEL_PATH.exists():
            raise ModelNotFoundError(
                "Trained model not found.\nRun  python train_model.py  once, then restart the app.")
        try:
            self.model = joblib.load(MODEL_PATH)
        except Exception as exc:
            raise ModelNotFoundError(
                f"The model file could not be loaded ({exc}).\n"
                "Re-train it with  python train_model.py") from exc
        self.metadata = load_metadata()

    def predict(self, values):
        if not self.is_loaded:
            raise ModelNotFoundError("Model is not loaded.")
        frame = pd.DataFrame([[float(values[k]) for k in FEATURE_NAMES]], columns=FEATURE_NAMES)
        pred = int(self.model.predict(frame)[0])
        proba = float(self.model.predict_proba(frame)[0][1])
        return PredictionResult(pred, CLASS_NAMES[pred], proba,
                                datetime.now().strftime("%Y-%m-%d %H:%M:%S"))


def load_metadata():
    try:
        return json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
