import os
import json
import shutil
import sqlite3
from datetime import datetime
import pandas as pd

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_PATH = os.path.join(ROOT_DIR, "data", "readmission_system.db")


def get_db_path() -> str:
    return DB_PATH


def backup_db(db_path: str = DB_PATH):
    if os.path.isfile(db_path):
        shutil.copy2(db_path, db_path + ".bak")


def connect(db_path: str = DB_PATH) -> sqlite3.Connection:
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    con = sqlite3.connect(db_path)
    con.execute("""
        CREATE TABLE IF NOT EXISTS raw_data (
            batch TEXT,
            admission_id TEXT,
            patient_id TEXT,
            admit_date TEXT,
            los_days INTEGER,
            comorbidity_count INTEGER,
            charlson_index INTEGER,
            age INTEGER,
            hba1c REAL,
            ward_type TEXT,
            admit_type TEXT,
            readmitted_30d INTEGER,
            payload_json TEXT,
            PRIMARY KEY (batch, admission_id)
        )
    """)
    con.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            batch TEXT,
            admission_id TEXT,
            patient_id TEXT,
            probability REAL,
            at_risk INTEGER,
            model_version TEXT,
            PRIMARY KEY (batch, admission_id)
        )
    """)
    con.execute("""
        CREATE TABLE IF NOT EXISTS metrics_history (
            batch TEXT,
            processed_at TEXT,
            metric TEXT,
            value REAL,
            PRIMARY KEY (batch, metric)
        )
    """)
    con.execute("""
        CREATE TABLE IF NOT EXISTS runs (
            run_id INTEGER PRIMARY KEY AUTOINCREMENT,
            batch TEXT,
            started_at TEXT,
            status TEXT,
            rows INTEGER,
            model_version TEXT,
            duration_sec REAL,
            message TEXT
        )
    """)
    con.commit()
    return con


def _clean_val(v):
    if pd.isna(v):
        return None
    if hasattr(v, "item"):
        return v.item()
    return str(v) if isinstance(v, pd.Timestamp) else v


def save_raw(con: sqlite3.Connection, df: pd.DataFrame, batch: str):
    records = df.to_dict(orient="records")
    rows = []
    for rec in records:
        clean_rec = {k: _clean_val(v) for k, v in rec.items()}
        rows.append((
            batch,
            str(clean_rec.get("admission_id", "")),
            str(clean_rec.get("patient_id", "")),
            str(clean_rec.get("admit_date", "")),
            int(clean_rec["los_days"]) if clean_rec.get("los_days") is not None else None,
            int(clean_rec["comorbidity_count"]) if clean_rec.get("comorbidity_count") is not None else None,
            int(clean_rec["charlson_index"]) if clean_rec.get("charlson_index") is not None else None,
            int(clean_rec["age"]) if clean_rec.get("age") is not None else None,
            float(clean_rec["hba1c"]) if clean_rec.get("hba1c") is not None else None,
            str(clean_rec.get("ward_type", "")),
            str(clean_rec.get("admit_type", "")),
            int(clean_rec["readmitted_30d"]) if clean_rec.get("readmitted_30d") is not None else None,
            json.dumps(clean_rec, ensure_ascii=False),
        ))
    with con:
        con.executemany(
            "INSERT OR REPLACE INTO raw_data VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            rows,
        )


def save_predictions(con: sqlite3.Connection, batch: str, df: pd.DataFrame, proba, threshold: float, model_version: str):
    rows = []
    adm_ids = df["admission_id"].astype(str).tolist()
    pat_ids = df["patient_id"].astype(str).tolist() if "patient_id" in df.columns else [""] * len(df)
    for adm_id, pat_id, p in zip(adm_ids, pat_ids, proba):
        p_val = float(p)
        rows.append((batch, adm_id, pat_id, p_val, int(p_val >= threshold), model_version))
    with con:
        con.executemany(
            "INSERT OR REPLACE INTO predictions VALUES (?,?,?,?,?,?)",
            rows,
        )


def save_metrics(con: sqlite3.Connection, batch: str, metrics: dict, processed_at: str = None):
    ts = processed_at or datetime.now().isoformat(timespec="seconds")
    rows = [(batch, ts, k, float(v)) for k, v in metrics.items() if v is not None]
    with con:
        con.executemany(
            "INSERT OR REPLACE INTO metrics_history VALUES (?,?,?,?)",
            rows,
        )


def log_run(con: sqlite3.Connection, batch: str, status: str, rows_cnt: int, model_version: str, duration_sec: float, message: str):
    ts = datetime.now().isoformat(timespec="seconds")
    with con:
        con.execute(
            "INSERT INTO runs (batch, started_at, status, rows, model_version, duration_sec, message) VALUES (?,?,?,?,?,?,?)",
            (batch, ts, status, int(rows_cnt), model_version, round(float(duration_sec), 3), message),
        )