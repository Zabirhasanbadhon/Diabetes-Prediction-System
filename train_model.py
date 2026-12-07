"""Train, tune, compare and save the diabetes classification model.

Usage:
    python train_model.py                      # download dataset if needed
    python train_model.py --data my_file.csv   # use a manually downloaded file
"""
import argparse
import io
import json
import os
import platform
import sys
import warnings
from datetime import datetime

# Silence a harmless scikit-learn deprecation notice (also in worker processes).
os.environ.setdefault("PYTHONWARNINGS", "ignore::FutureWarning")
warnings.filterwarnings("ignore", category=FutureWarning)

import joblib
import numpy as np
import sklearn
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from modules import dataset as ds
from modules.config import (CLASS_NAMES, DATASET_PATH, DISCLAIMER, FEATURE_NAMES, METADATA_PATH,
                            MODEL_PATH, MODELS_DIR, POPULATION_NOTE, TARGET)
from modules.preprocessing import build_pipeline

SELECTION_WEIGHTS = {"roc_auc": 0.4, "recall": 0.3, "f1": 0.3}
SELECTION_STRATEGY = (
    "Each model is tuned with 5-fold stratified GridSearchCV (optimising ROC-AUC) on the "
    "training split only. The winner is the model with the highest composite cross-validation "
    "score on the training split: 0.4 x ROC-AUC + 0.3 x Recall + 0.3 x F1. Recall is weighted "
    "heavily because missing a diabetic case is costlier than a false alarm, and accuracy is "
    "deliberately excluded because the classes are imbalanced. The hold-out test set is used "
    "only for the final, unbiased report and never for selection."
)


def candidate_models(seed):
    return {
        "Logistic Regression": (
            LogisticRegression(max_iter=2000, random_state=seed),
            {"model__C": [0.01, 0.1, 1, 10], "model__class_weight": [None, "balanced"]}),
        "Decision Tree": (
            DecisionTreeClassifier(random_state=seed),
            {"model__max_depth": [3, 4, 5, 7], "model__min_samples_leaf": [5, 10, 20]}),
        "Random Forest": (
            RandomForestClassifier(random_state=seed, n_jobs=-1),
            {"model__n_estimators": [200], "model__max_depth": [None, 5, 8],
             "model__min_samples_leaf": [1, 3, 5]}),
        "K-Nearest Neighbors": (
            KNeighborsClassifier(),
            {"model__n_neighbors": [5, 7, 11, 15, 21], "model__weights": ["uniform", "distance"]}),
        "Support Vector Machine": (
            SVC(probability=True, random_state=seed),
            {"model__C": [0.5, 1, 5], "model__gamma": ["scale", "auto"]}),
        "Gradient Boosting": (
            GradientBoostingClassifier(random_state=seed),
            {"model__n_estimators": [100, 200], "model__learning_rate": [0.03, 0.1],
             "model__max_depth": [2, 3]}),
    }


def evaluate(pipeline, X_test, y_test):
    pred = pipeline.predict(X_test)
    proba = pipeline.predict_proba(X_test)[:, 1]
    return {
        "accuracy": float(accuracy_score(y_test, pred)),
        "precision": float(precision_score(y_test, pred, zero_division=0)),
        "recall": float(recall_score(y_test, pred)),
        "f1": float(f1_score(y_test, pred)),
        "roc_auc": float(roc_auc_score(y_test, proba)),
    }, confusion_matrix(y_test, pred, labels=[0, 1]).tolist(), \
        classification_report(y_test, pred, target_names=["Non-Diabetic", "Diabetic"],
                              output_dict=True, zero_division=0), \
        classification_report(y_test, pred, target_names=["Non-Diabetic", "Diabetic"],
                              zero_division=0)


def prepare_dataset(args):
    if args.data:
        src = args.data
        if not src.exists():
            sys.exit(f"File not found: {src}")
        DATASET_PATH.parent.mkdir(parents=True, exist_ok=True)
        ds.read_dataset_file(src).to_csv(DATASET_PATH, index=False)  # validate + normalise
        print(f"Using dataset {src} (saved as {DATASET_PATH})")
    elif not DATASET_PATH.exists():
        if args.no_download or not ds.download_dataset():
            sys.exit("\n" + ds.manual_instructions())
    try:
        return ds.load_dataset(DATASET_PATH)
    except Exception as exc:
        sys.exit(f"Dataset problem: {exc}\n\n{ds.manual_instructions()}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=__import__("pathlib").Path, help="path to a diabetes CSV")
    parser.add_argument("--no-download", action="store_true", help="never try to download")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--cv", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    print("=" * 70, "\n1. DATASET\n" + "=" * 70)
    raw = prepare_dataset(args)
    buf = io.StringIO()
    raw.info(buf=buf)
    print(buf.getvalue())
    report = ds.quality_report(raw)
    print("Missing values       :", report["missing_values"])
    print("Duplicate rows       :", report["duplicate_rows"])
    print("Negative values      :", {k: v for k, v in report["negative_values"].items() if v})
    print("Zeros (invalid=missing):", report["zero_values_invalid"])
    print("Class distribution   :", {CLASS_NAMES[k]: v for k, v in report["class_counts"].items()})
    print("NOTE:", POPULATION_NOTE)

    print("\n" + "=" * 70, "\n2. PREPROCESSING\n" + "=" * 70)
    df, clean_info = ds.clean_dataset(raw)
    print(clean_info)
    print("Zero values in medical columns are treated as missing and median-imputed "
          "inside the pipeline (fit on training data only).")
    X, y = df[FEATURE_NAMES], df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, stratify=y, random_state=args.seed)
    print(f"Train: {len(X_train)} rows | Test: {len(X_test)} rows (stratified)")

    print("\n" + "=" * 70, "\n3. TRAINING & COMPARISON\n" + "=" * 70)
    cv = StratifiedKFold(n_splits=args.cv, shuffle=True, random_state=args.seed)
    results, fitted = {}, {}
    for name, (estimator, grid) in candidate_models(args.seed).items():
        print(f"\n--- {name} ---")
        search = GridSearchCV(build_pipeline(estimator), grid, scoring="roc_auc", cv=cv,
                              n_jobs=-1, refit=True)
        search.fit(X_train, y_train)
        best = search.best_estimator_
        cvs = cross_validate(best, X_train, y_train, cv=cv, scoring=list(SELECTION_WEIGHTS), n_jobs=-1)
        cv_scores = {m: float(np.mean(cvs[f"test_{m}"])) for m in SELECTION_WEIGHTS}
        composite = float(sum(SELECTION_WEIGHTS[m] * cv_scores[m] for m in SELECTION_WEIGHTS))
        test_metrics, cm, rep_dict, rep_text = evaluate(best, X_test, y_test)
        results[name] = {
            "best_params": {k.replace("model__", ""): v for k, v in search.best_params_.items()},
            "cv": {**cv_scores, "composite": composite},
            "test": test_metrics,
            "confusion_matrix": cm,
            "classification_report": rep_dict,
        }
        fitted[name] = best
        print("Best params :", results[name]["best_params"])
        print("CV scores   :", {k: round(v, 4) for k, v in results[name]["cv"].items()})
        print("Test metrics:", {k: round(v, 4) for k, v in test_metrics.items()})
        print("Confusion matrix [[TN, FP], [FN, TP]]:", cm)
        print(rep_text)

    best_name = max(results, key=lambda n: results[n]["cv"]["composite"])
    print("=" * 70, f"\n4. SELECTED MODEL: {best_name}\n" + "=" * 70)
    print(SELECTION_STRATEGY)

    print("\n| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |\n|---|---|---|---|---|---|")
    for n, r in results.items():
        t = r["test"]
        star = " **(selected)**" if n == best_name else ""
        print(f"| {n}{star} | {t['accuracy']:.3f} | {t['precision']:.3f} | {t['recall']:.3f} "
              f"| {t['f1']:.3f} | {t['roc_auc']:.3f} |")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(fitted[best_name], MODEL_PATH)
    metadata = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "python_version": platform.python_version(),
        "sklearn_version": sklearn.__version__,
        "features": FEATURE_NAMES,
        "class_names": {str(k): v for k, v in CLASS_NAMES.items()},
        "best_model": best_name,
        "selection_strategy": SELECTION_STRATEGY,
        "selection_weights": SELECTION_WEIGHTS,
        "dataset": {
            "name": "Pima Indians Diabetes Database",
            "path": str(DATASET_PATH.relative_to(DATASET_PATH.parent.parent)),
            "rows_raw": clean_info["rows_before"],
            "rows_used": clean_info["rows_after"],
            "cleaning": clean_info,
            "class_counts": {str(k): v for k, v in
                             df[TARGET].value_counts().sort_index().to_dict().items()},
            "zero_values_treated_as_missing": report["zero_values_invalid"],
            "population_note": POPULATION_NOTE,
        },
        "split": {"test_size": args.test_size, "train_rows": len(X_train),
                  "test_rows": len(X_test), "random_state": args.seed, "stratified": True},
        "models": results,
        "disclaimer": DISCLAIMER,
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"\nSaved model    -> {MODEL_PATH}\nSaved metadata -> {METADATA_PATH}")
    print("Done. Start the app with:  python app.py")


if __name__ == "__main__":
    main()
