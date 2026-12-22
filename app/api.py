import os
import sys
import json
import sqlite3
from typing import Literal, Optional

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.storage import DB_PATH

app = FastAPI(title="API анализа вероятности повторной госпитализации", version="1.0")

_MODEL_CACHE = {"version": None, "model": None, "info": None}


def get_active_model():
    cur_path = os.path.join(ROOT_DIR, "models", "current.json")
    with open(cur_path, "r", encoding="utf-8") as f:
        cur = json.load(f)
    if _MODEL_CACHE["version"] != cur["current_version"]:
        _MODEL_CACHE["model"] = joblib.load(os.path.join(ROOT_DIR, cur["model_path"]))
        with open(os.path.join(ROOT_DIR, cur["info_path"]), "r", encoding="utf-8") as f:
            _MODEL_CACHE["info"] = json.load(f)
        _MODEL_CACHE["version"] = cur["current_version"]
    return _MODEL_CACHE["model"], _MODEL_CACHE["info"]


class PatientAdmission(BaseModel):
    admission_id: str
    patient_id: str = "P_API"
    los_days: int = Field(..., ge=1, le=90)
    age: int = Field(..., ge=0, le=110)
    charlson_index: int = Field(..., ge=0)
    comorbidity_count: int = Field(0, ge=0)
    prev_admissions: int = Field(0, ge=0)
    num_procedures: int = Field(1, ge=0)
    hba1c: Optional[float] = Field(6.5, ge=2.0, le=20.0)
    creatinine: Optional[float] = Field(1.0, ge=0.1, le=20.0)
    haemoglobin: Optional[float] = Field(13.0, ge=3.0, le=22.0)
    systolic_bp: Optional[float] = Field(125.0, ge=50.0, le=260.0)
    bpl_card: bool = False
    teaching: bool = False
    beds: int = Field(300, ge=1)
    n_diagnoses: int = Field(1, ge=1)
    admit_type: Literal["Emergency", "Elective", "Urgent", "Referral"] = "Emergency"
    ward_type: str = "General"
    gender: Literal["Male", "Female", "Other"] = "Male"
    insurance_type: str = "None"
    name: str = "City General Hospital"
    state_hosp: str = "Maharashtra"
    tier: str = "Tier 1"
    primary_diagnosis: str = "E11.9"
    diagnosis_category: str = "Endocrine"


@app.get("/health")
def health() -> dict:
    _, info = get_active_model()
    return {"status": "ok", "model_version": info["version"]}


@app.post("/predict")
def predict(patient: PatientAdmission) -> dict:
    model, info = get_active_model()
    row_df = pd.DataFrame([patient.model_dump()])
    proba = float(model.predict_proba(row_df)[0, 1])
    thr = float(info["threshold"])
    return {
        "admission_id": patient.admission_id,
        "probability": round(proba, 3),
        "at_risk": proba >= thr,
        "threshold": thr,
        "model_version": info["version"],
    }


@app.get("/metrics")
def metrics() -> dict:
    if not os.path.isfile(DB_PATH):
        return {"error": "Хранилище не инициализировано"}
    con = sqlite3.connect(DB_PATH)
    runs = pd.read_sql("SELECT batch FROM runs WHERE status = 'ok' ORDER BY run_id DESC LIMIT 1", con)
    if runs.empty:
        con.close()
        return {"error": "Нет обработанных порций"}
    last_batch = runs["batch"].iloc[0]
    m_df = pd.read_sql("SELECT metric, value FROM metrics_history WHERE batch = ?", con, params=(last_batch,))
    con.close()
    res = {"batch": last_batch}
    for _, r in m_df.iterrows():
        res[r["metric"]] = round(float(r["value"]), 4)
    return res