import os
import sys
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, recall_score

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.features import clean, pick_col
from src.quality import check_quality
from src.storage import connect, backup_db, save_raw, save_predictions, save_metrics, log_run


def load_active_model():
    cur_path = os.path.join(ROOT_DIR, "models", "current.json")
    with open(cur_path, "r", encoding="utf-8") as f:
        cur = json.load(f)
    model_path = os.path.join(ROOT_DIR, cur["model_path"])
    info_path = os.path.join(ROOT_DIR, cur["info_path"])
    model = joblib.load(model_path)
    with open(info_path, "r", encoding="utf-8") as f:
        info = json.load(f)
    return model, info


def compute_psi(expected: pd.Series, actual: pd.Series, n_bins: int = 10) -> float:
    exp = pd.to_numeric(expected, errors="coerce").dropna().values
    act = pd.to_numeric(actual, errors="coerce").dropna().values
    if len(exp) == 0 or len(act) == 0:
        return 0.0
    edges = np.unique(np.quantile(exp, np.linspace(0, 1, n_bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf
    exp_cnt, _ = np.histogram(exp, bins=edges)
    act_cnt, _ = np.histogram(act, bins=edges)
    exp_p = np.clip(exp_cnt / len(exp), 1e-4, None)
    act_p = np.clip(act_cnt / len(act), 1e-4, None)
    return float(np.sum((act_p - exp_p) * np.log(act_p / exp_p)))


def compute_metrics(df: pd.DataFrame, proba: np.ndarray, threshold: float, train_ref: pd.DataFrame) -> dict:
    ch_col = pick_col(df, ["charlson_index", "charlson_comorbidity_index"], required=True)
    hb_col = pick_col(df, ["hba1c", "HbA1c"], required=True)
    target_col = pick_col(df, ["readmitted_30d", "readmitted_30_days", "readmitted"], required=False)

    at_risk = (proba >= threshold).astype(int)
    metrics = {
        "n_rows": float(len(df)),
        "risk_share": float(at_risk.mean()),
        "expected_readmissions": float(proba.sum()),
        "mean_prob": float(proba.mean()),
        "high_charlson_share": float((pd.to_numeric(df[ch_col], errors="coerce") > 3).mean()),
        "hba1c_na_share": float(df[hb_col].isna().mean()),
        "psi_comorbidity_count": compute_psi(train_ref["comorbidity_count"], df["comorbidity_count"]) if "comorbidity_count" in df.columns else 0.0,
        "psi_los_days": compute_psi(train_ref["los_days"], df["los_days"]) if "los_days" in df.columns else 0.0,
    }
    if target_col and df[target_col].notna().all():
        yt = pd.to_numeric(df[target_col], errors="coerce").astype(int)
        metrics["actual_rate"] = float(yt.mean())
        metrics["roc_auc"] = float(roc_auc_score(yt, proba))
        metrics["recall"] = float(recall_score(yt, at_risk, zero_division=0))
        metrics["calib_diff"] = float(abs(metrics["mean_prob"] - metrics["actual_rate"]))
    return metrics


def process_batch(path: str, db_path: str = None) -> dict:
    t0 = time.perf_counter()
    con = connect(db_path) if db_path else connect()
    if db_path is None:
        backup_db()
    else:
        backup_db(db_path)

    batch = Path(path).stem
    raw = pd.read_csv(path)
    model, info = load_active_model()
    version = info["version"]
    threshold = float(info["threshold"])

    report = check_quality(raw)
    if not report["ok"]:
        failed = "; ".join(
            f"{k} ({v['violations']})"
            for k, v in report["checks"].items()
            if v["violations"] > 0 and v["blocking"]
        )
        duration = time.perf_counter() - t0
        log_run(con, batch, "rejected", len(raw), version, duration, failed)
        con.close()
        return {"batch": batch, "status": "rejected", "reason": failed}

    df = clean(raw)
    save_raw(con, df, batch)

    target_col = pick_col(df, ["readmitted_30d", "readmitted_30_days", "readmitted"], required=False)
    X = df.drop(columns=[target_col]) if target_col else df
    proba = model.predict_proba(X)[:, 1]
    save_predictions(con, batch, df, proba, threshold, version)

    train_ref = pd.read_csv(os.path.join(ROOT_DIR, "data", "processed", "train.csv"), usecols=["comorbidity_count", "los_days"])
    metrics = compute_metrics(df, proba, threshold, train_ref)
    save_metrics(con, batch, metrics)

    duration = time.perf_counter() - t0
    log_run(con, batch, "ok", len(df), version, duration, "")
    con.close()
    return {"batch": batch, "status": "ok", "model_version": version, "duration_sec": round(duration, 3), **{k: round(v, 4) for k, v in metrics.items()}}


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Использование: python src/process_batch.py <путь_к_csv>")
        sys.exit(1)
    res = process_batch(sys.argv[1])
    print(json.dumps(res, ensure_ascii=False, indent=2))