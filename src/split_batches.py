import os
import pandas as pd

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    raw_dir = os.path.join(ROOT_DIR, "data", "raw")
    os.makedirs(os.path.join(ROOT_DIR, "data", "processed"), exist_ok=True)
    os.makedirs(os.path.join(ROOT_DIR, "data", "incoming"), exist_ok=True)

    admissions = pd.read_csv(os.path.join(raw_dir, "admissions.csv"), parse_dates=["admit_date"])
    patients = pd.read_csv(os.path.join(raw_dir, "patients.csv"))
    diagnoses = pd.read_csv(os.path.join(raw_dir, "diagnoses.csv"))
    hospitals = pd.read_csv(os.path.join(raw_dir, "hospitals.csv"))
    billing = pd.read_csv(os.path.join(raw_dir, "billing.csv"))

    diag_agg = diagnoses.groupby("admission_id", as_index=False).agg(
        n_diagnoses=("admission_id", "count"),
        primary_diagnosis=("icd10_code", "first"),
        diagnosis_category=("diag_category", "first"),
    )
    df = (
        admissions.merge(patients, on="patient_id", how="left")
        .merge(hospitals, on="hospital_id", how="left")
        .merge(diag_agg, on="admission_id", how="left")
    )
    if "insurance_type" in billing.columns and "insurance_type" not in df.columns:
        df = df.merge(billing[["admission_id", "insurance_type"]].drop_duplicates("admission_id"), on="admission_id", how="left")

    history = df[df["admit_date"] <= "2022-12-31"]
    history.to_csv(os.path.join(ROOT_DIR, "data", "processed", "history.csv"), index=False)

    periods = [
        ("2023-01-01", "2023-06-30"),
        ("2023-07-01", "2023-12-31"),
        ("2024-01-01", "2024-06-30"),
        ("2024-07-01", "2024-12-31"),
    ]
    for idx, (start, end) in enumerate(periods, start=1):
        part = df[(df["admit_date"] >= start) & (df["admit_date"] <= end)]
        part.to_csv(os.path.join(ROOT_DIR, "data", "incoming", f"batch_{idx:02d}.csv"), index=False)


if __name__ == "__main__":
    main()