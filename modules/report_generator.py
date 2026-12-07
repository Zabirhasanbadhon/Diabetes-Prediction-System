"""CSV exports and the plain-text prediction summary report."""
import csv
from datetime import datetime

from .config import APP_NAME, DIABETIC, DISCLAIMER, NON_DIABETIC, EXPORTS_DIR

HISTORY_HEADERS = ["record_id", "pregnancies", "glucose", "blood_pressure", "skin_thickness",
                   "insulin", "bmi", "diabetes_pedigree_function", "age", "result",
                   "probability", "created_at"]


def default_filename(prefix, ext):
    EXPORTS_DIR.mkdir(parents=True, exist_ok=True)
    return f"{prefix}_{datetime.now():%Y%m%d_%H%M%S}.{ext}"


def export_history_csv(rows, path):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=HISTORY_HEADERS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def export_evaluation_csv(metadata, path):
    models = (metadata or {}).get("models")
    if not models:
        raise ValueError("No evaluation results found. Run train_model.py first.")
    best = metadata.get("best_model")
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "selected", "test_accuracy", "test_precision", "test_recall",
                    "test_f1", "test_roc_auc", "cv_roc_auc", "cv_recall", "cv_f1",
                    "cv_composite", "tn", "fp", "fn", "tp", "best_params"])
        for name, r in models.items():
            t, cv, cm = r["test"], r["cv"], r["confusion_matrix"]
            w.writerow([name, name == best, *(round(t[k], 4) for k in
                        ("accuracy", "precision", "recall", "f1", "roc_auc")),
                        *(round(cv[k], 4) for k in ("roc_auc", "recall", "f1", "composite")),
                        cm[0][0], cm[0][1], cm[1][0], cm[1][1], r["best_params"]])
    return len(models)


def generate_summary_report(path, stats, rows, metadata):
    lines = [f"{APP_NAME} - Prediction Summary Report",
             f"Generated: {datetime.now():%Y-%m-%d %H:%M:%S}", "=" * 64, "",
             "PREDICTION SUMMARY",
             f"  Total predictions      : {stats['total']}",
             f"  {DIABETIC:<23}: {stats['diabetic']}",
             f"  {NON_DIABETIC:<23}: {stats['non_diabetic']}"]
    if stats["total"]:
        lines.append(f"  Share flagged diabetic : {stats['diabetic'] / stats['total']:.1%}")
        probs = [r["probability"] for r in rows if r["probability"] is not None]
        if probs:
            lines.append(f"  Mean model probability : {sum(probs) / len(probs):.1%}")
        lines += ["", "MOST RECENT PREDICTIONS (up to 10)"]
        for r in rows[:10]:
            lines.append(f"  {r['created_at']}  {r['record_id']}  {r['result']:<24} "
                         f"p={r['probability']:.1%}  glucose={r['glucose']:g} "
                         f"bmi={r['bmi']:g} age={r['age']:g}")
    lines += ["", "MODEL"]
    if metadata and metadata.get("best_model"):
        best = metadata["best_model"]
        t = metadata["models"][best]["test"]
        lines += [f"  Selected model : {best}",
                  f"  Trained        : {metadata.get('created_at', 'n/a')}",
                  "  Hold-out test metrics: " + ", ".join(
                      f"{k}={t[k]:.3f}" for k in ("accuracy", "precision", "recall", "f1", "roc_auc"))]
    else:
        lines.append("  No trained model metadata available.")
    lines += ["", "DISCLAIMER", f"  {DISCLAIMER}", ""]
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
