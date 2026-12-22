import os
import sys
import numpy as np
import pandas as pd

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)


def create_drift_batch():
    b4 = pd.read_csv(os.path.join(ROOT_DIR, "data", "incoming", "batch_04.csv"))
    rng = np.random.default_rng(42)
    df = b4.copy()

    # Уникальные идентификаторы следующей порции (январь-июнь 2025)
    df["admission_id"] = "D_" + df["admission_id"].astype(str)
    df["admit_date"] = pd.to_datetime(df["admit_date"]) + pd.DateOffset(months=6)

    # Имитация сезонной вспышки обострений: сдвиг ключевых признаков и роста реадмиссий
    mask_sev = rng.random(len(df)) < 0.75
    df.loc[mask_sev, "comorbidity_count"] = df.loc[mask_sev, "comorbidity_count"] + 2
    df.loc[mask_sev, "los_days"] = (df.loc[mask_sev, "los_days"] + 5).clip(1, 90)
    df.loc[mask_sev, "charlson_index"] = df.loc[mask_sev, "charlson_index"] + 1
    df.loc[mask_sev, "hba1c"] = (df.loc[mask_sev, "hba1c"] + 1.0).round(2)

    # Рост фактической доли реадмиссий в условиях вспышки (до ~21%)
    flip_mask = (df["readmitted_30d"] == 0) & (df["comorbidity_count"] >= 4) & (rng.random(len(df)) < 0.16)
    df.loc[flip_mask, "readmitted_30d"] = 1

    out_path = os.path.join(ROOT_DIR, "data", "incoming", "batch_05_drift.csv")
    df.to_csv(out_path, index=False)
    print(f"Создана стресс-порция с дрейфом: {out_path} ({len(df)} записей, доля реадмиссий: {df['readmitted_30d'].mean()*100:.2f}%)")


if __name__ == "__main__":
    create_drift_batch()