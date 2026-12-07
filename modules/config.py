"""Central configuration: paths, feature specifications, colours.

All paths are relative to the project directory, so the project can be moved
or cloned anywhere without editing the code.
"""
from dataclasses import dataclass
from pathlib import Path

APP_NAME = "ZaBir ⁙ Diabetes Prediction System"
APP_VERSION = "1.0.0"

BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = BASE_DIR / "dataset"
MODELS_DIR = BASE_DIR / "models"
DATABASE_DIR = BASE_DIR / "database"
ASSETS_DIR = BASE_DIR / "assets"
ICONS_DIR = ASSETS_DIR / "icons"
EXPORTS_DIR = BASE_DIR / "exports"

DATASET_PATH = DATASET_DIR / "diabetes.csv"
MODEL_PATH = MODELS_DIR / "diabetes_model.pkl"
METADATA_PATH = MODELS_DIR / "model_metadata.json"
DB_PATH = DATABASE_DIR / "diabetes_history.db"

TARGET = "Outcome"
CLASS_NAMES = {0: "Non-Diabetic Prediction", 1: "Diabetic Prediction"}
NON_DIABETIC = CLASS_NAMES[0]
DIABETIC = CLASS_NAMES[1]

# Columns where a value of 0 is physiologically impossible and therefore
# represents a *missing* measurement (the Pima dataset encodes it this way).
ZERO_AS_MISSING = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]


@dataclass(frozen=True)
class FeatureSpec:
    key: str
    label: str
    unit: str
    min: float
    max: float
    integer: bool = False
    hint: str = ""


FEATURES = [
    FeatureSpec("Pregnancies", "Pregnancies", "count", 0, 20, True, "Whole number, 0 - 20"),
    FeatureSpec("Glucose", "Glucose", "mg/dL", 20, 600, False, "Plasma glucose, 20 - 600"),
    FeatureSpec("BloodPressure", "Blood Pressure", "mm Hg", 20, 250, False, "Diastolic, 20 - 250"),
    FeatureSpec("SkinThickness", "Skin Thickness", "mm", 0, 100, False,
                "Triceps fold, 0 - 100 (0 = not measured)"),
    FeatureSpec("Insulin", "Insulin", "\u03bcU/mL", 0, 900, False,
                "2-hour serum insulin, 0 - 900 (0 = not measured)"),
    FeatureSpec("BMI", "BMI", "kg/m\u00b2", 8, 80, False, "Body mass index, 8 - 80"),
    FeatureSpec("DiabetesPedigreeFunction", "Diabetes Pedigree Function", "decimal", 0.01, 3.0,
                False, "Family-history score, 0.01 - 3.0"),
    FeatureSpec("Age", "Age", "years", 1, 120, True, "Whole number, 1 - 120"),
]
FEATURE_NAMES = [f.key for f in FEATURES]

POPULATION_NOTE = (
    "The Pima Indians Diabetes Database describes 768 women of Pima Indian heritage, "
    "aged 21 or older, from one specific population. A model trained on it may not "
    "generalise to other populations, ages, sexes or clinical settings."
)

DISCLAIMER = (
    "Educational machine-learning project. The output is NOT a medical diagnosis and "
    "is not a substitute for laboratory testing, medical evaluation or professional "
    "advice. The probability shown is the model's raw score for the positive class; "
    "it is not a confirmed diagnosis and not a calibrated clinical risk for an "
    "individual. Consult a qualified healthcare professional about your health."
)

COLORS = {
    "bg": "#101827",
    "sidebar": "#172337",
    "card": "#1B2A41",
    "input": "#0F1A2B",
    "border": "#2A3B55",
    "primary": "#14B8A6",
    "secondary": "#3B82F6",
    "success": "#22C55E",
    "warning": "#F59E0B",
    "danger": "#EF4444",
    "text": "#FFFFFF",
    "muted": "#9CA3AF",
}
