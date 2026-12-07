"""Matplotlib chart builders. Each function draws onto a supplied Figure
(no pyplot, so it works inside Tkinter and in headless tests)."""
from collections import OrderedDict

from .config import COLORS, DIABETIC, NON_DIABETIC

C = COLORS
GREEN, ORANGE = C["success"], C["warning"]


def _prepare(fig, title):
    fig.clear()
    fig.patch.set_facecolor(C["card"])
    ax = fig.add_subplot(111)
    ax.set_facecolor(C["card"])
    ax.set_title(title, color=C["text"], fontsize=11, pad=10)
    ax.tick_params(colors=C["muted"], labelsize=8)
    for side in ax.spines.values():
        side.set_color(C["border"])
    return ax


def _message(ax, text):
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ax.spines.values():
        side.set_visible(False)
    ax.text(0.5, 0.5, text, ha="center", va="center", color=C["muted"], fontsize=10,
            transform=ax.transAxes, wrap=True)


def _finish(fig):
    try:
        fig.tight_layout()
    except Exception:
        pass


def plot_prediction_distribution(fig, diabetic, non_diabetic):
    ax = _prepare(fig, "Prediction Distribution")
    if diabetic + non_diabetic == 0:
        _message(ax, "No predictions yet.\nMake a prediction to see this chart.")
    else:
        _, _, autotexts = ax.pie(
            [non_diabetic, diabetic], colors=[GREEN, ORANGE], startangle=90,
            autopct=lambda p: f"{p:.0f}%" if p > 0 else "", pctdistance=0.78,
            wedgeprops={"width": 0.45, "edgecolor": C["card"]},
            textprops={"color": C["text"], "fontsize": 9})
        ax.legend(["Non-Diabetic", "Diabetic"], loc="lower center", ncol=2, frameon=False,
                  labelcolor=C["muted"], fontsize=8, bbox_to_anchor=(0.5, -0.08))
        ax.text(0, 0, str(diabetic + non_diabetic), ha="center", va="center",
                color=C["text"], fontsize=16, fontweight="bold")
        ax.set_aspect("equal")
    _finish(fig)


def plot_history_over_time(fig, rows):
    ax = _prepare(fig, "Predictions Over Time")
    if not rows:
        _message(ax, "No prediction history yet.")
        _finish(fig)
        return
    days = OrderedDict()
    for r in sorted(rows, key=lambda r: r["created_at"]):
        day = days.setdefault(r["created_at"][:10], [0, 0])
        day[1 if r["result"] == DIABETIC else 0] += 1
    items = list(days.items())[-14:]
    labels = [d[5:] for d, _ in items]
    non = [v[0] for _, v in items]
    dia = [v[1] for _, v in items]
    x = range(len(items))
    ax.bar(x, non, width=0.6, color=GREEN, label="Non-Diabetic")
    ax.bar(x, dia, width=0.6, bottom=non, color=ORANGE, label="Diabetic")
    ax.set_xlim(-0.8, max(len(items), 4) - 0.2)
    ax.set_ylim(0, max(n + d for n, d in zip(non, dia)) * 1.35)
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.yaxis.get_major_locator().set_params(integer=True)
    ax.set_ylabel("Predictions", color=C["muted"], fontsize=8)
    ax.legend(frameon=False, labelcolor=C["muted"], fontsize=8, ncol=2, loc="upper left")
    _finish(fig)


def plot_model_comparison(fig, metadata):
    ax = _prepare(fig, "Model Comparison (hold-out test set)")
    models = (metadata or {}).get("models")
    if not models:
        _message(ax, "Model metadata not found.\nRun  python train_model.py")
        _finish(fig)
        return
    metrics = [("accuracy", C["muted"]), ("recall", GREEN), ("f1", C["secondary"]),
               ("roc_auc", C["primary"])]
    names = list(models)
    width = 0.2
    for i, (m, color) in enumerate(metrics):
        vals = [models[n]["test"][m] for n in names]
        ax.bar([p + i * width for p in range(len(names))], vals, width,
               label={"roc_auc": "ROC-AUC", "f1": "F1"}.get(m, m.capitalize()), color=color)
    ax.set_xticks([p + 1.5 * width for p in range(len(names))])
    ax.set_xticklabels([n.replace(" ", "\n") for n in names], fontsize=7)
    ax.set_ylim(0, 1.05)
    best = metadata.get("best_model")
    if best in names:
        ax.get_xticklabels()[names.index(best)].set_color(C["primary"])
        ax.get_xticklabels()[names.index(best)].set_fontweight("bold")
    ax.legend(frameon=False, labelcolor=C["muted"], fontsize=7, ncol=4, loc="upper center",
              bbox_to_anchor=(0.5, 1.0))
    _finish(fig)


def plot_class_distribution(fig, metadata):
    ax = _prepare(fig, "Dataset Class Distribution")
    counts = ((metadata or {}).get("dataset") or {}).get("class_counts")
    if not counts:
        _message(ax, "Dataset information not found.\nRun  python train_model.py")
        _finish(fig)
        return
    vals = [counts.get("0", 0), counts.get("1", 0)]
    bars = ax.bar(["Non-Diabetic (0)", "Diabetic (1)"], vals, color=[GREEN, ORANGE], width=0.5)
    total = sum(vals) or 1
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v}\n({v / total:.0%})", ha="center",
                va="bottom", color=C["text"], fontsize=9)
    ax.set_ylim(0, max(vals) * 1.25 if max(vals) else 1)
    _finish(fig)


def plot_confusion_matrix(fig, metadata):
    best = (metadata or {}).get("best_model")
    ax = _prepare(fig, f"Confusion Matrix - {best or 'selected model'}")
    cm = (((metadata or {}).get("models") or {}).get(best) or {}).get("confusion_matrix")
    if not cm:
        _message(ax, "Model metadata not found.\nRun  python train_model.py")
        _finish(fig)
        return
    top = max(max(r) for r in cm) or 1
    ax.imshow(cm, cmap="GnBu", vmin=0, vmax=top * 1.6)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i][j]), ha="center", va="center", fontsize=16,
                    fontweight="bold", color="#0B1220")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Pred. Non-Diabetic", "Pred. Diabetic"], fontsize=8)
    ax.set_yticklabels(["Actual\nNon-Diabetic", "Actual\nDiabetic"], fontsize=8)
    _finish(fig)
