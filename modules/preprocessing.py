"""Preprocessing pipeline shared by training and prediction.

Keeping this in one module guarantees that inference applies exactly the same
transformations as training. All steps live inside a scikit-learn Pipeline, so
imputation medians and scaling statistics are learned from training data only
(no data leakage) and are saved together with the model.
"""
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from .config import FEATURE_NAMES, ZERO_AS_MISSING


def zeros_to_nan(X):
    """Replace physiologically impossible zeros with NaN (= missing)."""
    X = pd.DataFrame(X, columns=FEATURE_NAMES) if not isinstance(X, pd.DataFrame) else X.copy()
    for col in ZERO_AS_MISSING:
        X[col] = X[col].astype(float).replace(0, np.nan)
    return X


def build_pipeline(estimator):
    """zeros->NaN, median imputation, standard scaling, then the classifier.

    Median imputation is used because Insulin, SkinThickness and others are
    strongly right-skewed, so the median is more robust than the mean.
    """
    return Pipeline([
        ("zeros_to_nan", FunctionTransformer(zeros_to_nan, validate=False)),
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", estimator),
    ])
