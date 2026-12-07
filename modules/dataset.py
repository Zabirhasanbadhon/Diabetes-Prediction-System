"""Dataset acquisition, loading, validation and cleaning."""
import io
import urllib.request

import pandas as pd
from pandas.api.types import is_numeric_dtype

from .config import (DATASET_DIR, DATASET_PATH, FEATURE_NAMES, TARGET, ZERO_AS_MISSING)

# Public mirrors of the Pima Indians Diabetes Database (768 rows).
SOURCES = [
    "https://raw.githubusercontent.com/plotly/datasets/master/diabetes.csv",
    "https://raw.githubusercontent.com/npradaschnor/Pima-Indians-Diabetes-Dataset/master/diabetes.csv",
    "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv",
]

_TARGET_ALIASES = {"outcome", "class", "target", "diabetes", "label"}
_COLUMN_ALIASES = {"preg": "Pregnancies", "plas": "Glucose", "pres": "BloodPressure",
                   "skin": "SkinThickness", "insu": "Insulin", "mass": "BMI",
                   "pedi": "DiabetesPedigreeFunction"}  # OpenML short names
_LABEL_MAP = {"tested_positive": 1, "tested_negative": 0, "positive": 1, "negative": 0,
              "yes": 1, "no": 0, "true": 1, "false": 0, "1": 1, "0": 0}


def manual_instructions():
    return (
        "Could not download the dataset automatically.\n"
        "Manual download:\n"
        "  1. Open https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database\n"
        "     (or search 'Pima Indians Diabetes' at https://www.openml.org/).\n"
        "  2. Download diabetes.csv.\n"
        f"  3. Save it as: {DATASET_PATH}\n"
        "     or run:  python train_model.py --data path/to/diabetes.csv\n"
    )


def _looks_numeric(name):
    try:
        float(str(name))
        return True
    except ValueError:
        return False


def normalize_dataframe(df):
    """Return a frame with canonical feature names + 'Outcome' (0/1)."""
    if len(df.columns) != len(FEATURE_NAMES) + 1:
        raise ValueError(f"Expected {len(FEATURE_NAMES) + 1} columns, found {len(df.columns)}.")
    cols = [str(c).strip() for c in df.columns]
    canon = {f.lower(): f for f in FEATURE_NAMES}
    canon.update(_COLUMN_ALIASES)
    renamed = []
    for c in cols:
        lc = c.lower()
        if lc in canon:
            renamed.append(canon[lc])
        elif lc == "age":
            renamed.append("Age")
        elif lc in _TARGET_ALIASES:
            renamed.append(TARGET)
        else:
            renamed.append(c)
    df = df.copy()
    df.columns = renamed
    missing = [c for c in FEATURE_NAMES + [TARGET] if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing expected columns: {missing}")
    df = df[FEATURE_NAMES + [TARGET]].copy()
    if not is_numeric_dtype(df[TARGET]):
        df[TARGET] = df[TARGET].astype(str).str.strip().str.lower().map(_LABEL_MAP)
    return df


def read_dataset_file(source):
    """Read a CSV path or text buffer, with or without a header row."""
    df = pd.read_csv(source, skipinitialspace=True)
    if all(_looks_numeric(c) for c in df.columns):  # header-less file
        if hasattr(source, "seek"):
            source.seek(0)
        df = pd.read_csv(source, header=None, skipinitialspace=True)
        df.columns = FEATURE_NAMES + [TARGET]
    return normalize_dataframe(df)


def load_dataset(path=DATASET_PATH):
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at {path}")
    return read_dataset_file(path)


def download_dataset(dest=DATASET_PATH, timeout=20, log=print):
    """Try each public mirror; save a validated copy as dataset/diabetes.csv."""
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    for url in SOURCES:
        try:
            log(f"Downloading dataset from {url} ...")
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                text = resp.read().decode("utf-8", errors="replace")
            df = read_dataset_file(io.StringIO(text))
            if len(df) < 700:
                raise ValueError(f"Unexpected row count: {len(df)}")
            df.to_csv(dest, index=False)
            log(f"Saved dataset ({len(df)} rows) to {dest}")
            return True
        except Exception as exc:  # network, parsing, validation
            log(f"  failed: {exc}")
    return False


def quality_report(df):
    """Missing values, duplicates, invalid values and data types."""
    return {
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "dtypes": {c: str(t) for c, t in df.dtypes.items()},
        "missing_values": {c: int(v) for c, v in df.isna().sum().items()},
        "duplicate_rows": int(df.duplicated().sum()),
        "zero_values_invalid": {c: int((df[c] == 0).sum()) for c in ZERO_AS_MISSING},
        "negative_values": {c: int((pd.to_numeric(df[c], errors="coerce") < 0).sum())
                            for c in FEATURE_NAMES},
        "class_counts": {int(k): int(v) for k, v in df[TARGET].value_counts().sort_index().items()},
    }


def clean_dataset(df):
    """Coerce to numeric, null out negatives, drop duplicates / unlabeled rows.

    Zeros in medical columns are NOT removed here; they are converted to NaN and
    median-imputed inside the training pipeline so no information leaks from the
    test set.
    """
    info = {"rows_before": int(len(df))}
    df = df.copy()
    for col in FEATURE_NAMES + [TARGET]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    neg = 0
    for col in FEATURE_NAMES:
        mask = df[col] < 0
        neg += int(mask.sum())
        df.loc[mask, col] = float("nan")
    info["negative_values_nulled"] = neg
    before = len(df)
    df = df.dropna(subset=[TARGET])
    info["unlabeled_rows_dropped"] = int(before - len(df))
    before = len(df)
    df = df.drop_duplicates()
    info["duplicates_removed"] = int(before - len(df))
    df[TARGET] = df[TARGET].astype(int)
    df = df.reset_index(drop=True)
    info["rows_after"] = int(len(df))
    return df, info
