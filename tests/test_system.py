import os
import sys
import time
import pandas as pd
from fastapi.testclient import TestClient

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from app.api import app
from src.process_batch import process_batch

client = TestClient(app)


def test_health():
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert "model_version" in data


def test_predict_valid():
    payload = {
        "admission_id": "TEST_001",
        "los_days": 8,
        "age": 68,
        "charlson_index": 4,
        "comorbidity_count": 3,
        "prev_admissions": 2,
        "hba1c": 8.4,
        "admit_type": "Emergency",
        "gender": "Male",
    }
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert data["admission_id"] == "TEST_001"
    assert 0.0 <= data["probability"] <= 1.0
    assert isinstance(data["at_risk"], bool)


def test_predict_invalid_422():
    bad_payload = {
        "admission_id": "BAD_001",
        "los_days": -5,
        "age": 150,
        "charlson_index": 2,
        "admit_type": "UnknownType",
    }
    resp = client.post("/predict", json=bad_payload)
    assert resp.status_code == 422


def test_batch_rejection_and_idempotency(tmp_path):
    db_file = str(tmp_path / "test_sys.db")
    corrupted = os.path.join(ROOT_DIR, "data", "corrupted_sample.csv")
    rej = process_batch(corrupted, db_path=db_file)
    assert rej["status"] == "rejected"

    b1 = os.path.join(ROOT_DIR, "data", "incoming", "batch_01.csv")
    ok1 = process_batch(b1, db_path=db_file)
    ok2 = process_batch(b1, db_path=db_file)
    assert ok1["status"] == "ok"
    assert ok1["n_rows"] == ok2["n_rows"]


def test_api_latency_200_requests():
    payload = {
        "admission_id": "BENCH_001",
        "los_days": 6,
        "age": 62,
        "charlson_index": 3,
        "comorbidity_count": 2,
        "prev_admissions": 1,
    }
    t0 = time.perf_counter()
    for _ in range(200):
        r = client.post("/predict", json=payload)
        assert r.status_code == 200
    avg_ms = (time.perf_counter() - t0) / 200 * 1000
    print(f"\nСреднее время ответа /predict (200 запросов): {avg_ms:.2f} мс")
    assert avg_ms < 200.0