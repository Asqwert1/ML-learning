import pandas as pd
from src.features import pick_col


REQUIRED_GROUPS = [
    ("admission_id", ["admission_id", "visit_id", "encounter_id"]),
    ("patient_id", ["patient_id", "pat_id", "subject_id"]),
    ("los_days", ["los_days", "length_of_stay", "los", "stay_days"]),
    ("age", ["age", "patient_age"]),
    ("charlson_index", ["charlson_index", "charlson_comorbidity_index", "charlson", "cci"]),
    ("hba1c", ["hba1c", "HbA1c", "a1c"]),
]


def check_quality(df: pd.DataFrame) -> dict:
    """Проверяет порцию данных на соответствие требованиям качества Q1–Q7."""
    found = {}
    missing = []
    for canonical, cands in REQUIRED_GROUPS:
        col = pick_col(df, cands, required=False)
        if col is None:
            missing.append(canonical)
        else:
            found[canonical] = col

    if missing:
        rep = {
            "Q1 Присутствуют все обязательные поля схемы": {
                "violations": len(missing),
                "blocking": True,
                "details": f"отсутствуют: {missing}",
            }
        }
        return {"ok": False, "rows": len(df), "checks": rep}

    adm_col = found["admission_id"]
    los_col = found["los_days"]
    age_col = found["age"]
    ch_col = found["charlson_index"]
    hb_col = found["hba1c"]

    los_num = pd.to_numeric(df[los_col], errors="coerce")
    age_num = pd.to_numeric(df[age_col], errors="coerce")
    ch_num = pd.to_numeric(df[ch_col], errors="coerce")

    checks = {
        "Q1 Присутствуют все обязательные поля схемы": (0, True),
        f"Q2 {adm_col} не пуст и уникален в порции": (
            int(df[adm_col].isna().sum() + df[adm_col].duplicated().sum()),
            True,
        ),
        f"Q3 {los_col} в диапазоне 1..90": (
            int((~los_num.between(1, 90)).sum()),
            True,
        ),
        f"Q4 {age_col} в диапазоне 0..110": (
            int((~age_num.between(0, 110)).sum()),
            True,
        ),
        f"Q5 Доля пропусков {hb_col} не более 15%": (
            int(df[hb_col].isna().mean() > 0.15),
            False,
        ),
        f"Q6 {ch_col} >= 0": (
            int((ch_num < 0).sum()),
            False,
        ),
        "Q7 В порции не менее 100 записей": (
            int(len(df) < 100),
            True,
        ),
    }

    rep = {k: {"violations": v, "blocking": b} for k, (v, b) in checks.items()}
    ok = not any(r["violations"] > 0 and r["blocking"] for r in rep.values())
    return {"ok": ok, "rows": len(df), "checks": rep}