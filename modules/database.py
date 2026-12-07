"""SQLite storage for prediction history (no personal data, generated IDs only)."""
import sqlite3
import uuid
from contextlib import closing
from datetime import datetime

from .config import DB_PATH, DATABASE_DIR, DIABETIC, NON_DIABETIC

COLUMNS = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI",
           "DiabetesPedigreeFunction", "Age"]


class PredictionDatabase:
    def __init__(self, path=DB_PATH):
        self.path = path
        DATABASE_DIR.mkdir(parents=True, exist_ok=True)
        self._create()

    def _connect(self):
        conn = sqlite3.connect(self.path)
        conn.row_factory = sqlite3.Row
        return conn

    def _create(self):
        with closing(self._connect()) as conn, conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS predictions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    record_id TEXT NOT NULL UNIQUE,
                    pregnancies REAL, glucose REAL, blood_pressure REAL, skin_thickness REAL,
                    insulin REAL, bmi REAL, diabetes_pedigree_function REAL, age REAL,
                    result TEXT NOT NULL,
                    probability REAL,
                    created_at TEXT NOT NULL
                )""")

    @staticmethod
    def new_record_id():
        return f"REC-{datetime.now():%Y%m%d}-{uuid.uuid4().hex[:6].upper()}"

    def add_prediction(self, values, result):
        record_id = self.new_record_id()
        with closing(self._connect()) as conn, conn:
            conn.execute(
                """INSERT INTO predictions (record_id, pregnancies, glucose, blood_pressure,
                   skin_thickness, insulin, bmi, diabetes_pedigree_function, age, result,
                   probability, created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
                (record_id, *[float(values[c]) for c in COLUMNS], result.label,
                 result.probability, result.timestamp))
        return record_id

    def get_predictions(self, search="", result_filter="All", limit=None):
        sql, params = "SELECT * FROM predictions WHERE 1=1", []
        if search.strip():
            like = f"%{search.strip()}%"
            sql += (" AND (record_id LIKE ? OR result LIKE ? OR created_at LIKE ?"
                    " OR CAST(age AS TEXT) LIKE ? OR CAST(glucose AS TEXT) LIKE ?)")
            params += [like] * 5
        if result_filter in (DIABETIC, NON_DIABETIC):
            sql += " AND result = ?"
            params.append(result_filter)
        sql += " ORDER BY id DESC"
        if limit:
            sql += " LIMIT ?"
            params.append(int(limit))
        with closing(self._connect()) as conn:
            return [dict(r) for r in conn.execute(sql, params).fetchall()]

    def delete_predictions(self, ids):
        ids = [int(i) for i in ids]
        if not ids:
            return 0
        with closing(self._connect()) as conn, conn:
            cur = conn.execute(
                f"DELETE FROM predictions WHERE id IN ({','.join('?' * len(ids))})", ids)
            return cur.rowcount

    def stats(self):
        with closing(self._connect()) as conn:
            row = conn.execute(
                """SELECT COUNT(*) AS total,
                          COALESCE(SUM(result = ?), 0) AS diabetic,
                          COALESCE(SUM(result = ?), 0) AS non_diabetic
                   FROM predictions""", (DIABETIC, NON_DIABETIC)).fetchone()
        return {"total": row["total"], "diabetic": row["diabetic"],
                "non_diabetic": row["non_diabetic"]}

    def latest(self):
        rows = self.get_predictions(limit=1)
        return rows[0] if rows else None
