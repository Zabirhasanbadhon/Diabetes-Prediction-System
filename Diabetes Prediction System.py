"""Diabetes Prediction System - Tkinter desktop application.

Run:  python app.py      (train the model first with: python train_model.py)
"""
import sys

try:
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk
except ImportError:
    sys.exit("Tkinter is not available. On Linux install it with:  sudo apt install python3-tk")

try:
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
    from matplotlib.figure import Figure
    from PIL import Image, ImageTk
    import joblib  # noqa: F401  (checked early so the error is friendly)
    import pandas  # noqa: F401
    import sklearn  # noqa: F401
except ImportError as exc:
    sys.exit(f"Missing dependency: {exc}\nInstall everything with:\n"
             "  python -m pip install -r requirements.txt")

from modules import analytics, assets, report_generator
from modules.config import (APP_NAME, APP_VERSION, COLORS, DATABASE_DIR, DB_PATH, DATASET_PATH,
                            DIABETIC, DISCLAIMER, EXPORTS_DIR, FEATURES, ICONS_DIR, METADATA_PATH,
                            MODEL_PATH, NON_DIABETIC, POPULATION_NOTE)
from modules.database import PredictionDatabase
from modules.predictor import DiabetesPredictor, ModelNotFoundError, validate_inputs

C = COLORS
FONT = "Segoe UI"
F_TITLE = (FONT, 20, "bold")
F_H2 = (FONT, 13, "bold")
F_BODY = (FONT, 10)
F_BOLD = (FONT, 10, "bold")
F_SMALL = (FONT, 9)
F_BIG = (FONT, 26, "bold")


# --------------------------------------------------------------------------- helpers
def lighten(hex_color, amount=0.15):
    hex_color = hex_color.lstrip("#")
    r, g, b = (int(hex_color[i:i + 2], 16) for i in (0, 2, 4))
    r, g, b = (int(v + (255 - v) * amount) for v in (r, g, b))
    return f"#{r:02x}{g:02x}{b:02x}"


def fmt_num(v):
    return f"{v:g}" if isinstance(v, (int, float)) else str(v)


def result_color(label):
    return C["warning"] if label == DIABETIC else C["success"]


class FlatButton(tk.Button):
    def __init__(self, parent, text, command, bg=None, fg="white", **kw):
        bg = bg or C["primary"]
        super().__init__(parent, text=text, command=command, bg=bg, fg=fg,
                         activebackground=lighten(bg), activeforeground=fg, relief="flat",
                         bd=0, cursor="hand2", font=F_BOLD, padx=16, pady=8, **kw)
        self._bg = bg
        self.bind("<Enter>", lambda e: self.configure(bg=lighten(self._bg)))
        self.bind("<Leave>", lambda e: self.configure(bg=self._bg))


class Card(tk.Frame):
    """Dark card with a thin border (stand-in for a rounded card in plain Tkinter)."""

    def __init__(self, parent, **kw):
        super().__init__(parent, bg=C["card"], highlightbackground=C["border"],
                         highlightthickness=1, **kw)


class ScrollableFrame(tk.Frame):
    def __init__(self, parent, bg=None):
        bg = bg or C["bg"]
        super().__init__(parent, bg=bg)
        self.canvas = tk.Canvas(self, bg=bg, highlightthickness=0)
        self.vsb = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.inner = tk.Frame(self.canvas, bg=bg)
        self._win = self.canvas.create_window((0, 0), window=self.inner, anchor="nw")
        self.canvas.configure(yscrollcommand=self.vsb.set)
        self.canvas.pack(side="left", fill="both", expand=True)
        self.vsb.pack(side="right", fill="y")
        self.inner.bind("<Configure>",
                        lambda e: self.canvas.configure(scrollregion=self.canvas.bbox("all")))
        self.canvas.bind("<Configure>", lambda e: self.canvas.itemconfigure(self._win, width=e.width))
        for seq in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
            self.canvas.bind_all(seq, self._on_wheel, add="+")

    def _on_wheel(self, event):
        if not self.winfo_ismapped():
            return
        px, py = self.winfo_pointerxy()
        if self.winfo_containing(px, py) is None:
            return
        x, y, w, h = self.winfo_rootx(), self.winfo_rooty(), self.winfo_width(), self.winfo_height()
        if not (x <= px <= x + w and y <= py <= y + h):
            return
        if self.inner.winfo_height() <= self.canvas.winfo_height():
            return
        if event.num == 4 or getattr(event, "delta", 0) > 0:
            self.canvas.yview_scroll(-2, "units")
        else:
            self.canvas.yview_scroll(2, "units")


class ChartCard(Card):
    def __init__(self, parent, title, draw_fn, height=300):
        super().__init__(parent)
        tk.Label(self, text=title, bg=C["card"], fg=C["text"], font=F_H2, anchor="w").pack(
            fill="x", padx=14, pady=(12, 0))
        self.fig = Figure(figsize=(5, 3.2), dpi=100, facecolor=C["card"])
        self.canvas = FigureCanvasTkAgg(self.fig, master=self)
        widget = self.canvas.get_tk_widget()
        widget.configure(height=height, bg=C["card"], highlightthickness=0)
        widget.pack(fill="both", expand=True, padx=8, pady=8)
        self.draw_fn = draw_fn

    def refresh(self):
        try:
            self.draw_fn(self.fig)
        except Exception as exc:  # never let a chart crash the UI
            self.fig.clear()
            self.fig.text(0.5, 0.5, f"Chart error: {exc}", ha="center", color=C["danger"])
        self.canvas.draw_idle()


def page_header(parent, title, subtitle=""):
    box = tk.Frame(parent, bg=C["bg"])
    tk.Label(box, text=title, bg=C["bg"], fg=C["text"], font=F_TITLE, anchor="w").pack(fill="x")
    if subtitle:
        tk.Label(box, text=subtitle, bg=C["bg"], fg=C["muted"], font=F_BODY, anchor="w").pack(fill="x")
    return box


def make_tree(parent, columns, height=10):
    """columns: list of (id, heading, width). Returns (frame, tree)."""
    frame = tk.Frame(parent, bg=C["card"])
    tree = ttk.Treeview(frame, columns=[c[0] for c in columns], show="headings", height=height,
                        style="Dark.Treeview")
    for cid, heading, width in columns:
        tree.heading(cid, text=heading)
        tree.column(cid, width=width, minwidth=50, anchor="center", stretch=True)
    vsb = ttk.Scrollbar(frame, orient="vertical", command=tree.yview)
    hsb = ttk.Scrollbar(frame, orient="horizontal", command=tree.xview)
    tree.configure(yscrollcommand=vsb.set, xscrollcommand=hsb.set)
    tree.grid(row=0, column=0, sticky="nsew")
    vsb.grid(row=0, column=1, sticky="ns")
    hsb.grid(row=1, column=0, sticky="ew")
    frame.rowconfigure(0, weight=1)
    frame.columnconfigure(0, weight=1)
    tree.tag_configure("diabetic", foreground=C["warning"])
    tree.tag_configure("non", foreground=C["success"])
    return frame, tree


HISTORY_COLUMNS = [
    ("record_id", "Record ID", 150), ("pregnancies", "Preg.", 55), ("glucose", "Glucose", 70),
    ("blood_pressure", "BP", 55), ("skin_thickness", "Skin", 55), ("insulin", "Insulin", 65),
    ("bmi", "BMI", 60), ("diabetes_pedigree_function", "DPF", 60), ("age", "Age", 50),
    ("result", "Prediction", 160), ("probability", "Probability", 85),
    ("created_at", "Date / Time", 140),
]


def fill_history_tree(tree, rows):
    tree.delete(*tree.get_children())
    for r in rows:
        values = []
        for cid, _, _ in HISTORY_COLUMNS:
            v = r[cid]
            if cid == "probability":
                v = "n/a" if v is None else f"{v:.1%}"
            elif cid not in ("record_id", "result", "created_at"):
                v = fmt_num(v)
            values.append(v)
        tree.insert("", "end", iid=str(r["id"]), values=values,
                    tags=("diabetic" if r["result"] == DIABETIC else "non",))


def apply_styles(root):
    style = ttk.Style(root)
    style.theme_use("clam")
    style.configure("Dark.Treeview", background=C["input"], fieldbackground=C["input"],
                    foreground=C["text"], rowheight=26, borderwidth=0, font=F_SMALL)
    style.configure("Dark.Treeview.Heading", background=C["sidebar"], foreground=C["text"],
                    relief="flat", font=(FONT, 9, "bold"))
    style.map("Dark.Treeview", background=[("selected", C["secondary"])],
              foreground=[("selected", "white")])
    style.map("Dark.Treeview.Heading", background=[("active", C["border"])])
    style.configure("TScrollbar", background=C["border"], troughcolor=C["bg"],
                    bordercolor=C["bg"], arrowcolor=C["muted"])
    style.configure("TCombobox", fieldbackground=C["input"], background=C["border"],
                    foreground=C["text"], arrowcolor=C["text"], bordercolor=C["border"])
    style.map("TCombobox", fieldbackground=[("readonly", C["input"])],
              foreground=[("readonly", C["text"])])
    root.option_add("*TCombobox*Listbox.background", C["input"])
    root.option_add("*TCombobox*Listbox.foreground", C["text"])


class Page(tk.Frame):
    def __init__(self, parent, app):
        super().__init__(parent, bg=C["bg"])
        self.app = app

    def on_show(self):
        pass


# --------------------------------------------------------------------------- dashboard
class DashboardPage(Page):
    def __init__(self, parent, app):
        super().__init__(parent, app)
        sf = ScrollableFrame(self)
        sf.pack(fill="both", expand=True)
        body = sf.inner
        body.columnconfigure((0, 1, 2, 3), weight=1, uniform="stat")
        pad = {"padx": 20}
        page_header(body, APP_NAME, "Dashboard overview").grid(
            row=0, column=0, columnspan=4, sticky="ew", pady=(20, 12), **pad)

        self.stat_vars = {}
        for i, (key, title, color) in enumerate([
                ("total", "Total Predictions", C["secondary"]),
                ("diabetic", "Diabetic Predictions", C["warning"]),
                ("non_diabetic", "Non-Diabetic Predictions", C["success"]),
                ("accuracy", "Model Accuracy (test)", C["primary"])]):
            card = Card(body)
            card.grid(row=1, column=i, sticky="nsew", padx=(20 if i == 0 else 6, 20 if i == 3 else 6),
                      pady=6)
            tk.Frame(card, bg=color, height=4).pack(fill="x")
            tk.Label(card, text=title, bg=C["card"], fg=C["muted"], font=F_SMALL).pack(
                anchor="w", padx=14, pady=(10, 0))
            var = tk.StringVar(value="-")
            self.stat_vars[key] = var
            tk.Label(card, textvariable=var, bg=C["card"], fg=C["text"], font=F_BIG).pack(
                anchor="w", padx=14, pady=(0, 12))

        # latest prediction + evaluation summary
        self.latest_var = tk.StringVar()
        self.eval_var = tk.StringVar()
        for col, (title, var) in enumerate([("Latest Prediction", self.latest_var),
                                            ("Model Evaluation Summary", self.eval_var)]):
            card = Card(body)
            card.grid(row=2, column=col * 2, columnspan=2, sticky="nsew",
                      padx=(20 if col == 0 else 6, 6 if col == 0 else 20), pady=6)
            tk.Label(card, text=title, bg=C["card"], fg=C["text"], font=F_H2).pack(
                anchor="w", padx=14, pady=(12, 4))
            lbl = tk.Label(card, textvariable=var, bg=C["card"], fg=C["muted"], font=F_BODY,
                           justify="left", anchor="nw", wraplength=420)
            lbl.pack(fill="both", expand=True, padx=14, pady=(0, 14))
            card.bind("<Configure>", lambda e, l=lbl: l.configure(wraplength=max(200, e.width - 30)))

        self.chart = ChartCard(body, "Prediction Distribution",
                               lambda fig: analytics.plot_prediction_distribution(
                                   fig, *self._counts()), height=280)
        self.chart.grid(row=3, column=0, columnspan=2, sticky="nsew", padx=(20, 6), pady=6)

        recent = Card(body)
        recent.grid(row=3, column=2, columnspan=2, sticky="nsew", padx=(6, 20), pady=6)
        tk.Label(recent, text="Recent Prediction History", bg=C["card"], fg=C["text"],
                 font=F_H2).pack(anchor="w", padx=14, pady=(12, 6))
        cols = [("record_id", "Record ID", 140), ("result", "Prediction", 150),
                ("probability", "Prob.", 60), ("created_at", "Date / Time", 130)]
        frame, self.tree = make_tree(recent, cols, height=9)
        frame.pack(fill="both", expand=True, padx=10, pady=(0, 10))
        tk.Frame(body, height=20, bg=C["bg"]).grid(row=4, column=0)

    def _counts(self):
        s = self.app.db.stats()
        return s["diabetic"], s["non_diabetic"]

    def on_show(self):
        app = self.app
        s = app.db.stats()
        for k in ("total", "diabetic", "non_diabetic"):
            self.stat_vars[k].set(str(s[k]))
        meta = app.predictor.metadata
        best = meta.get("best_model")
        if best:
            t = meta["models"][best]["test"]
            self.stat_vars["accuracy"].set(f"{t['accuracy']:.1%}")
            self.eval_var.set(
                f"Selected model: {best}\n"
                f"Accuracy {t['accuracy']:.1%}   Precision {t['precision']:.1%}\n"
                f"Recall {t['recall']:.1%}   F1 {t['f1']:.1%}   ROC-AUC {t['roc_auc']:.3f}\n"
                "(hold-out test set; see Analytics and Reports for details)")
        else:
            self.stat_vars["accuracy"].set("n/a")
            self.eval_var.set("No trained model found.\nRun  python train_model.py  and restart.")
        latest = app.db.latest()
        if latest:
            self.latest_var.set(
                f"{latest['result']}\nModel probability: {latest['probability']:.1%}\n"
                f"{latest['created_at']}   |   {latest['record_id']}")
        else:
            self.latest_var.set("No predictions yet. Open 'Predict' to create one.")
        self._fill_recent()
        self.chart.refresh()

    def _fill_recent(self):
        self.tree.delete(*self.tree.get_children())
        for r in self.app.db.get_predictions(limit=8):
            prob = "n/a" if r["probability"] is None else f"{r['probability']:.0%}"
            self.tree.insert("", "end", iid=str(r["id"]),
                             values=(r["record_id"], r["result"], prob, r["created_at"]),
                             tags=("diabetic" if r["result"] == DIABETIC else "non",))


# --------------------------------------------------------------------------- predict
class PredictPage(Page):
    def __init__(self, parent, app):
        super().__init__(parent, app)
        sf = ScrollableFrame(self)
        sf.pack(fill="both", expand=True)
        body = sf.inner
        body.columnconfigure((0, 1), weight=1, uniform="cols")
        page_header(body, "Diabetes Prediction",
                    "Enter medical measurements to get a model-based prediction").grid(
            row=0, column=0, columnspan=2, sticky="ew", padx=20, pady=(20, 12))

        # ---- form
        form = Card(body)
        form.grid(row=1, column=0, sticky="nsew", padx=(20, 8), pady=6)
        tk.Label(form, text="Patient Measurements", bg=C["card"], fg=C["text"], font=F_H2).pack(
            anchor="w", padx=16, pady=(14, 6))
        self.model_banner = tk.Label(form, text="", bg=C["card"], fg=C["warning"], font=F_SMALL,
                                     justify="left", wraplength=420)
        self.model_banner.pack(anchor="w", padx=16)
        self.vars, self.err_labels, self.entries = {}, {}, {}
        for spec in FEATURES:
            row = tk.Frame(form, bg=C["card"])
            row.pack(fill="x", padx=16, pady=(6, 0))
            head = tk.Frame(row, bg=C["card"])
            head.pack(fill="x")
            tk.Label(head, text=spec.label, bg=C["card"], fg=C["text"], font=F_BOLD).pack(side="left")
            tk.Label(head, text=f"({spec.unit})", bg=C["card"], fg=C["muted"], font=F_SMALL).pack(
                side="left", padx=6)
            var = tk.StringVar()
            self.vars[spec.key] = var
            entry = tk.Entry(row, textvariable=var, bg=C["input"], fg=C["text"],
                             insertbackground=C["text"], relief="flat", font=(FONT, 11),
                             highlightthickness=1, highlightbackground=C["border"],
                             highlightcolor=C["primary"])
            entry.pack(fill="x", ipady=5, pady=(3, 0))
            entry.bind("<Return>", lambda e: self.on_predict())
            self.entries[spec.key] = entry
            tk.Label(row, text=spec.hint, bg=C["card"], fg=C["muted"], font=(FONT, 8),
                     anchor="w").pack(fill="x")
            err = tk.Label(row, text="", bg=C["card"], fg=C["danger"], font=(FONT, 8), anchor="w")
            err.pack(fill="x")
            self.err_labels[spec.key] = err
        btns = tk.Frame(form, bg=C["card"])
        btns.pack(fill="x", padx=16, pady=14)
        FlatButton(btns, "Predict", self.on_predict).pack(side="left")
        FlatButton(btns, "Clear", self.on_clear, bg=C["border"]).pack(side="left", padx=8)

        # ---- result
        res = Card(body)
        res.grid(row=1, column=1, sticky="nsew", padx=(8, 20), pady=6)
        tk.Label(res, text="Prediction Result", bg=C["card"], fg=C["text"], font=F_H2).pack(
            anchor="w", padx=16, pady=(14, 6))
        self.banner = tk.Label(res, text="No prediction yet", bg=C["input"], fg=C["muted"],
                               font=(FONT, 18, "bold"), pady=18)
        self.banner.pack(fill="x", padx=16)
        self.prob_var = tk.StringVar(value="Estimated probability: -")
        tk.Label(res, textvariable=self.prob_var, bg=C["card"], fg=C["text"], font=F_BOLD,
                 anchor="w").pack(fill="x", padx=16, pady=(12, 4))
        self.bar = tk.Canvas(res, height=14, bg=C["input"], highlightthickness=0)
        self.bar.pack(fill="x", padx=16)
        self._prob, self._prob_color = None, C["primary"]
        self.bar.bind("<Configure>", lambda e: self._draw_bar())
        self.meta_var = tk.StringVar()
        tk.Label(res, textvariable=self.meta_var, bg=C["card"], fg=C["muted"], font=F_SMALL,
                 justify="left", anchor="w").pack(fill="x", padx=16, pady=(10, 0))
        tk.Label(res, text="Input summary", bg=C["card"], fg=C["text"], font=F_BOLD,
                 anchor="w").pack(fill="x", padx=16, pady=(12, 2))
        self.summary_var = tk.StringVar(value="-")
        tk.Label(res, textvariable=self.summary_var, bg=C["card"], fg=C["muted"], font=F_SMALL,
                 justify="left", anchor="w").pack(fill="x", padx=16)
        note = ("A model probability is not a confirmed medical diagnosis and not an individual's "
                "calibrated clinical risk. It is the model's score for the positive class, learned "
                "from one specific population.")
        tk.Label(res, text=note, bg=C["card"], fg=C["secondary"], font=F_SMALL, justify="left",
                 wraplength=420, anchor="w").pack(fill="x", padx=16, pady=(14, 4))
        self.disc = tk.Label(res, text="Disclaimer: " + DISCLAIMER, bg=C["card"], fg=C["warning"],
                             font=(FONT, 8), justify="left", wraplength=420, anchor="w")
        self.disc.pack(fill="x", padx=16, pady=(4, 16))
        res.bind("<Configure>", lambda e: self.disc.configure(wraplength=max(220, e.width - 40)))
        tk.Frame(body, height=20, bg=C["bg"]).grid(row=2, column=0)

    def _draw_bar(self):
        self.bar.delete("all")
        if self._prob is None:
            return
        w = max(self.bar.winfo_width(), 1)
        self.bar.create_rectangle(0, 0, w * self._prob, 14, fill=self._prob_color, width=0)

    def on_show(self):
        if self.app.predictor.is_loaded:
            self.model_banner.configure(text="")
        else:
            self.model_banner.configure(
                text="Model not loaded. Run  python train_model.py  and restart the app.")

    def on_clear(self):
        for key, var in self.vars.items():
            var.set("")
            self.err_labels[key].configure(text="")
            self.entries[key].configure(highlightbackground=C["border"])

    def on_predict(self):
        raw = {k: v.get() for k, v in self.vars.items()}
        values, errors = validate_inputs(raw)
        for key in self.vars:
            msg = errors.get(key, "")
            self.err_labels[key].configure(text=msg)
            self.entries[key].configure(highlightbackground=C["danger"] if msg else C["border"])
        if errors:
            self.entries[next(iter(errors))].focus_set()
            return
        if not self.app.predictor.is_loaded:
            messagebox.showwarning("Model not available",
                                   self.app.model_error or "Train the model with: python train_model.py")
            return
        try:
            result = self.app.predictor.predict(values)
            record_id = self.app.db.add_prediction(values, result)
        except Exception as exc:
            messagebox.showerror("Prediction failed", f"{type(exc).__name__}: {exc}")
            return
        color = result_color(result.label)
        self.banner.configure(text=result.label, bg=color, fg="white")
        self.prob_var.set(f"Estimated probability of the diabetic class: {result.probability:.1%}")
        self._prob, self._prob_color = result.probability, color
        self._draw_bar()
        self.meta_var.set(f"Date / time: {result.timestamp}\nRecord ID: {record_id} (saved to history)")
        self.summary_var.set("\n".join(
            f"{s.label}: {fmt_num(values[s.key])} {s.unit}" for s in FEATURES))


# --------------------------------------------------------------------------- history
class HistoryPage(Page):
    def __init__(self, parent, app):
        super().__init__(parent, app)
        page_header(self, "Prediction History", "Saved predictions (generated record IDs only)").pack(
            fill="x", padx=20, pady=(20, 10))
        bar = tk.Frame(self, bg=C["bg"])
        bar.pack(fill="x", padx=20, pady=(0, 10))
        tk.Label(bar, text="Search", bg=C["bg"], fg=C["muted"], font=F_SMALL).pack(side="left")
        self.search_var = tk.StringVar()
        entry = tk.Entry(bar, textvariable=self.search_var, bg=C["input"], fg=C["text"],
                         insertbackground=C["text"], relief="flat", width=24, font=F_BODY,
                         highlightthickness=1, highlightbackground=C["border"],
                         highlightcolor=C["primary"])
        entry.pack(side="left", padx=(6, 14), ipady=4)
        entry.bind("<KeyRelease>", lambda e: self.refresh())
        tk.Label(bar, text="Filter", bg=C["bg"], fg=C["muted"], font=F_SMALL).pack(side="left")
        self.filter_var = tk.StringVar(value="All")
        combo = ttk.Combobox(bar, textvariable=self.filter_var, state="readonly", width=22,
                             values=["All", NON_DIABETIC, DIABETIC])
        combo.pack(side="left", padx=(6, 14))
        combo.bind("<<ComboboxSelected>>", lambda e: self.refresh())
        FlatButton(bar, "Refresh", self.refresh, bg=C["secondary"]).pack(side="left", padx=4)
        FlatButton(bar, "Delete Selected", self.delete_selected, bg=C["danger"]).pack(side="left", padx=4)
        FlatButton(bar, "Export CSV", self.export_csv).pack(side="left", padx=4)

        card = Card(self)
        card.pack(fill="both", expand=True, padx=20, pady=(0, 6))
        frame, self.tree = make_tree(card, HISTORY_COLUMNS, height=14)
        frame.pack(fill="both", expand=True, padx=8, pady=8)
        self.count_var = tk.StringVar()
        tk.Label(self, textvariable=self.count_var, bg=C["bg"], fg=C["muted"], font=F_SMALL,
                 anchor="w").pack(fill="x", padx=22, pady=(0, 12))
        self.rows = []

    def on_show(self):
        self.refresh()

    def refresh(self):
        self.rows = self.app.db.get_predictions(self.search_var.get(), self.filter_var.get())
        fill_history_tree(self.tree, self.rows)
        self.count_var.set(f"{len(self.rows)} record(s) shown")

    def delete_selected(self):
        ids = self.tree.selection()
        if not ids:
            messagebox.showinfo("Delete", "Select one or more records first.")
            return
        if not messagebox.askyesno("Confirm delete",
                                   f"Permanently delete {len(ids)} selected record(s)?"):
            return
        try:
            self.app.db.delete_predictions(ids)
        except Exception as exc:
            messagebox.showerror("Delete failed", str(exc))
        self.refresh()

    def export_csv(self):
        export_history(self.rows)


def export_history(rows):
    if not rows:
        messagebox.showinfo("Export", "There are no records to export.")
        return
    path = filedialog.asksaveasfilename(
        title="Export prediction history", defaultextension=".csv", initialdir=EXPORTS_DIR,
        initialfile=report_generator.default_filename("prediction_history", "csv"),
        filetypes=[("CSV files", "*.csv")])
    if not path:
        return
    try:
        n = report_generator.export_history_csv(rows, path)
        messagebox.showinfo("Export complete", f"Exported {n} record(s) to:\n{path}")
    except OSError as exc:
        messagebox.showerror("Export failed", str(exc))


# --------------------------------------------------------------------------- analytics
class AnalyticsPage(Page):
    def __init__(self, parent, app):
        super().__init__(parent, app)
        sf = ScrollableFrame(self)
        sf.pack(fill="both", expand=True)
        body = sf.inner
        body.columnconfigure((0, 1), weight=1, uniform="cols")
        head = tk.Frame(body, bg=C["bg"])
        head.grid(row=0, column=0, columnspan=2, sticky="ew", padx=20, pady=(20, 12))
        page_header(head, "Analytics", "Prediction history and model evaluation charts").pack(
            side="left")
        FlatButton(head, "Refresh Charts", self.on_show, bg=C["secondary"]).pack(side="right")
        db, pred = app.db, app.predictor
        specs = [
            ("Diabetic vs Non-Diabetic Predictions",
             lambda f: analytics.plot_prediction_distribution(
                 f, db.stats()["diabetic"], db.stats()["non_diabetic"])),
            ("Prediction History Over Time",
             lambda f: analytics.plot_history_over_time(f, db.get_predictions())),
            ("Model Comparison",
             lambda f: analytics.plot_model_comparison(f, pred.metadata)),
            ("Dataset Class Distribution",
             lambda f: analytics.plot_class_distribution(f, pred.metadata)),
            ("Confusion Matrix (selected model)",
             lambda f: analytics.plot_confusion_matrix(f, pred.metadata)),
        ]
        self.charts = []
        for i, (title, fn) in enumerate(specs):
            chart = ChartCard(body, title, fn, height=300)
            r, c = divmod(i, 2)
            chart.grid(row=r + 1, column=c, sticky="nsew",
                       padx=(20, 8) if c == 0 else (8, 20), pady=6)
            self.charts.append(chart)
        tk.Frame(body, height=20, bg=C["bg"]).grid(row=5, column=0)

    def on_show(self):
        for chart in self.charts:
            chart.refresh()


# --------------------------------------------------------------------------- reports
class ReportsPage(Page):
    def __init__(self, parent, app):
        super().__init__(parent, app)
        sf = ScrollableFrame(self)
        sf.pack(fill="both", expand=True)
        body = sf.inner
        body.columnconfigure((0, 1, 2), weight=1, uniform="cols")
        page_header(body, "Reports & Export", "Export history, summaries and evaluation results").grid(
            row=0, column=0, columnspan=3, sticky="ew", padx=20, pady=(20, 12))
        actions = [
            ("Prediction History (CSV)", "Export every saved prediction to a CSV file.",
             "Export History", self.export_history_all),
            ("Prediction Summary Report", "Create a text report with counts, recent predictions and model metrics.",
             "Generate Report", self.make_summary),
            ("Evaluation Results (CSV)", "Export the metrics of all trained models.",
             "Export Evaluation", self.export_eval),
        ]
        for i, (title, desc, btn, cmd) in enumerate(actions):
            card = Card(body)
            card.grid(row=1, column=i, sticky="nsew", padx=(20 if i == 0 else 6, 20 if i == 2 else 6), pady=6)
            tk.Label(card, text=title, bg=C["card"], fg=C["text"], font=F_H2, anchor="w").pack(
                fill="x", padx=14, pady=(14, 4))
            lbl = tk.Label(card, text=desc, bg=C["card"], fg=C["muted"], font=F_SMALL,
                           justify="left", anchor="w", wraplength=260)
            lbl.pack(fill="x", padx=14)
            card.bind("<Configure>", lambda e, l=lbl: l.configure(wraplength=max(150, e.width - 30)))
            FlatButton(card, btn, cmd).pack(anchor="w", padx=14, pady=14)

        ev = Card(body)
        ev.grid(row=2, column=0, columnspan=3, sticky="nsew", padx=20, pady=6)
        tk.Label(ev, text="Model Evaluation Metrics (hold-out test set)", bg=C["card"],
                 fg=C["text"], font=F_H2).pack(anchor="w", padx=14, pady=(12, 6))
        cols = [("model", "Model", 190), ("accuracy", "Accuracy", 80), ("precision", "Precision", 80),
                ("recall", "Recall", 80), ("f1", "F1", 80), ("roc_auc", "ROC-AUC", 80),
                ("cv", "CV Composite", 100), ("sel", "Selected", 70)]
        frame, self.tree = make_tree(ev, cols, height=7)
        frame.pack(fill="both", expand=True, padx=10, pady=(0, 10))
        tk.Frame(body, height=20, bg=C["bg"]).grid(row=3, column=0)

    def on_show(self):
        self.tree.delete(*self.tree.get_children())
        meta = self.app.predictor.metadata
        best = meta.get("best_model")
        for name, r in (meta.get("models") or {}).items():
            t = r["test"]
            self.tree.insert("", "end", values=(
                name, f"{t['accuracy']:.3f}", f"{t['precision']:.3f}", f"{t['recall']:.3f}",
                f"{t['f1']:.3f}", f"{t['roc_auc']:.3f}", f"{r['cv']['composite']:.3f}",
                "Yes" if name == best else ""), tags=("non",) if name == best else ())

    def export_history_all(self):
        export_history(self.app.db.get_predictions())

    def _ask_path(self, title, prefix, ext, types):
        return filedialog.asksaveasfilename(
            title=title, defaultextension=f".{ext}", initialdir=EXPORTS_DIR,
            initialfile=report_generator.default_filename(prefix, ext), filetypes=types)

    def make_summary(self):
        path = self._ask_path("Save summary report", "prediction_summary", "txt",
                              [("Text files", "*.txt")])
        if not path:
            return
        try:
            db = self.app.db
            report_generator.generate_summary_report(
                path, db.stats(), db.get_predictions(), self.app.predictor.metadata)
            messagebox.showinfo("Report created", f"Summary report saved to:\n{path}")
        except Exception as exc:
            messagebox.showerror("Report failed", str(exc))

    def export_eval(self):
        if not self.app.predictor.metadata.get("models"):
            messagebox.showinfo("Export", "No evaluation results found.\nRun  python train_model.py  first.")
            return
        path = self._ask_path("Export evaluation results", "model_evaluation", "csv",
                              [("CSV files", "*.csv")])
        if not path:
            return
        try:
            n = report_generator.export_evaluation_csv(self.app.predictor.metadata, path)
            messagebox.showinfo("Export complete", f"Exported results for {n} models to:\n{path}")
        except Exception as exc:
            messagebox.showerror("Export failed", str(exc))


# --------------------------------------------------------------------------- settings
class SettingsPage(Page):
    def __init__(self, parent, app):
        super().__init__(parent, app)
        self.sf = ScrollableFrame(self)
        self.sf.pack(fill="both", expand=True)

    def _section(self, title, rows):
        card = Card(self.sf.inner)
        card.pack(fill="x", padx=20, pady=6)
        tk.Label(card, text=title, bg=C["card"], fg=C["primary"], font=F_H2, anchor="w").pack(
            fill="x", padx=14, pady=(12, 6))
        for key, value in rows:
            row = tk.Frame(card, bg=C["card"])
            row.pack(fill="x", padx=14, pady=2)
            tk.Label(row, text=key, bg=C["card"], fg=C["muted"], font=F_SMALL, width=22,
                     anchor="nw").pack(side="left", anchor="n")
            lbl = tk.Label(row, text=str(value), bg=C["card"], fg=C["text"], font=F_SMALL,
                           justify="left", anchor="w", wraplength=700)
            lbl.pack(side="left", fill="x", expand=True)
            card.bind("<Configure>", lambda e, l=lbl: l.configure(wraplength=max(250, e.width - 250)),
                      add="+")
        tk.Frame(card, height=10, bg=C["card"]).pack()

    def on_show(self):
        for child in self.sf.inner.winfo_children():
            child.destroy()
        page_header(self.sf.inner, "Settings & Information", "Application, model and data details").pack(
            fill="x", padx=20, pady=(20, 10))
        meta = self.app.predictor.metadata
        best = meta.get("best_model")
        ds = meta.get("dataset", {})
        self._section("Application", [("Name", APP_NAME), ("Version", APP_VERSION),
                                      ("Project folder", DATABASE_DIR.parent)])
        if best:
            self._section("Model", [
                ("Selected model", best), ("Trained", meta.get("created_at", "n/a")),
                ("scikit-learn", meta.get("sklearn_version", "n/a")),
                ("Features", ", ".join(meta.get("features", []))),
                ("Selection strategy", meta.get("selection_strategy", "")),
                ("Model file", MODEL_PATH), ("Metadata file", METADATA_PATH)])
        else:
            self._section("Model", [("Status", "Not trained. Run: python train_model.py"),
                                    ("Expected model file", MODEL_PATH)])
        counts = ds.get("class_counts", {})
        self._section("Dataset", [
            ("Name", ds.get("name", "Pima Indians Diabetes Database")),
            ("File", DATASET_PATH),
            ("Rows used", ds.get("rows_used", "n/a")),
            ("Class counts", f"Non-diabetic: {counts.get('0', 'n/a')}, Diabetic: {counts.get('1', 'n/a')}"),
            ("Source", "kaggle.com/datasets/uciml/pima-indians-diabetes-database"),
            ("Population note", POPULATION_NOTE)])
        s = self.app.db.stats()
        self._section("Database", [("Location", DB_PATH), ("Stored predictions", s["total"])])
        if best:
            t = meta["models"][best]["test"]
            self._section("Model Evaluation Summary", [
                (k.capitalize() if k != "roc_auc" else "ROC-AUC", f"{t[k]:.3f}")
                for k in ("accuracy", "precision", "recall", "f1", "roc_auc")])
        self._section("About", [
            ("Purpose", "Educational machine-learning project built with Python, scikit-learn and Tkinter."),
            ("Disclaimer", DISCLAIMER), ("License", "MIT")])


# --------------------------------------------------------------------------- main window
class App(tk.Tk):
    NAV = [("dashboard", "Dashboard", DashboardPage), ("predict", "Predict", PredictPage),
           ("history", "History", HistoryPage), ("analytics", "Analytics", AnalyticsPage),
           ("reports", "Reports", ReportsPage), ("settings", "Settings", SettingsPage)]

    def __init__(self):
        super().__init__()
        self.title(APP_NAME)
        self.geometry("1280x820")
        self.minsize(1000, 650)
        self.configure(bg=C["bg"])
        logo_path = assets.ensure_assets()
        self._logo = Image.open(logo_path)
        self.iconphoto(True, ImageTk.PhotoImage(self._logo.resize((64, 64))))
        apply_styles(self)

        self.db = PredictionDatabase()
        self.predictor = DiabetesPredictor()
        self.model_error = None
        self.current = None
        try:
            self.predictor.load()
        except ModelNotFoundError as exc:
            self.model_error = str(exc)

        self.columnconfigure(1, weight=1)
        self.rowconfigure(0, weight=1)
        self._build_sidebar()
        content = tk.Frame(self, bg=C["bg"])
        content.grid(row=0, column=1, sticky="nsew")
        content.rowconfigure(0, weight=1)
        content.columnconfigure(0, weight=1)
        self.pages = {}
        for key, _, cls in self.NAV:
            page = cls(content, self)
            page.grid(row=0, column=0, sticky="nsew")
            self.pages[key] = page
        self.show_page("dashboard")
        if self.model_error:
            self.after(400, lambda: messagebox.showwarning(
                "Model not found",
                f"{self.model_error}\n\nThe app will open, but predictions are disabled "
                "until a model is trained."))

    def _build_sidebar(self):
        side = tk.Frame(self, bg=C["sidebar"], width=230)
        side.grid(row=0, column=0, sticky="ns")
        side.grid_propagate(False)
        brand = tk.Frame(side, bg=C["sidebar"])
        brand.pack(fill="x", padx=16, pady=(22, 24))
        self._brand_img = ImageTk.PhotoImage(self._logo.resize((36, 36), Image.LANCZOS))
        tk.Label(brand, image=self._brand_img, bg=C["sidebar"]).pack(side="left")
        tk.Label(brand, text="ZaBir\nHaSan", bg=C["sidebar"], fg=C["text"],
                 font=(FONT, 12, "bold"), justify="left").pack(side="left", padx=10)
        self.nav_buttons, self._icons = {}, {}
        for key, label, _ in self.NAV:
            self._icons[key] = (
                ImageTk.PhotoImage(Image.open(ICONS_DIR / f"{key}.png")),
                ImageTk.PhotoImage(Image.open(ICONS_DIR / f"{key}_active.png")))
            btn = tk.Button(side, text=f"  {label}", image=self._icons[key][0], compound="left",
                            anchor="w", relief="flat", bd=0, cursor="hand2", font=(FONT, 11),
                            bg=C["sidebar"], fg=C["muted"], activebackground=C["card"],
                            activeforeground=C["text"], padx=18, pady=11,
                            command=lambda k=key: self.show_page(k))
            btn.pack(fill="x", padx=10, pady=2)
            btn.bind("<Enter>", lambda e, k=key: self._hover(k, True))
            btn.bind("<Leave>", lambda e, k=key: self._hover(k, False))
            self.nav_buttons[key] = btn
        tk.Label(side, text="Educational use only.\nNot a medical diagnosis.", bg=C["sidebar"],
                 fg=C["muted"], font=(FONT, 8), justify="left").pack(side="bottom", anchor="w",
                                                                    padx=18, pady=16)

    def _hover(self, key, inside):
        if key != self.current:
            self.nav_buttons[key].configure(bg=C["card"] if inside else C["sidebar"])

    def show_page(self, key):
        self.current = key
        for k, btn in self.nav_buttons.items():
            active = k == key
            btn.configure(bg=C["primary"] if active else C["sidebar"],
                          fg="white" if active else C["muted"],
                          image=self._icons[k][1 if active else 0])
        page = self.pages[key]
        page.tkraise()
        try:
            page.on_show()
        except Exception as exc:
            messagebox.showerror("Error", f"Could not load '{key}' page:\n{type(exc).__name__}: {exc}")


def main():
    app = App()
    app.mainloop()


if __name__ == "__main__":
    main()
