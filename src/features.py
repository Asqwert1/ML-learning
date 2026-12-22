import re
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler


# Поля, которые категорически нельзя подавать в модель (утечки, ключи, даты, цели)
LEAKAGE_KEYWORDS = (
    "readmit",
    "target",
    "label",
    "outcome",
    "mortality",
    "died",
    "discharge_date",
    "bill",
    "cost",
    "amount",
    "subsidy",
    "spend",
    "charge",
    "payment",
    "oop",
)


def pick_col(df: pd.DataFrame, candidates: list, required: bool = False):
    cols_lower = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in cols_lower:
            return cols_lower[cand.lower()]
    if required:
        raise KeyError(f"Не найден столбец из {candidates}. Доступно: {list(df.columns)}")
    return None


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Беспараметрическая очистка данных до обучения и при инференсе."""
    df = df.copy()
    adm_col = pick_col(df, ["admission_id", "visit_id", "encounter_id"])
    if adm_col:
        df = df.drop_duplicates(subset=[adm_col]).copy()

    charlson_col = pick_col(df, ["charlson_comorbidity_index", "charlson_index", "charlson", "cci"])
    if charlson_col:
        vals = pd.to_numeric(df[charlson_col], errors="coerce")
        vals = vals.mask(vals < 0, np.nan)
        df[charlson_col] = vals

    los_col = pick_col(df, ["length_of_stay", "los_days", "los", "stay_days"])
    if los_col:
        df[los_col] = pd.to_numeric(df[los_col], errors="coerce").clip(lower=1, upper=90)

    age_col = pick_col(df, ["age", "patient_age"])
    if age_col:
        df[age_col] = pd.to_numeric(df[age_col], errors="coerce").clip(lower=0, upper=110)

    return df


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Конструирование трёх новых признаков: charlson_high, lab_score, age_group.
    Все вычисления беспараметрические (не используют статистик выборки -> нет утечки
    и одинаково работают на пакете данных и на одиночном запросе в API).
    """
    df = df.copy()

    # 1. charlson_high: бинаризация индекса коморбидности Чарльсона (> 3)
    charlson_col = pick_col(df, ["charlson_comorbidity_index", "charlson_index", "charlson", "cci"])
    if charlson_col:
        ch = pd.to_numeric(df[charlson_col], errors="coerce")
        df["charlson_high"] = np.where(ch.isna(), np.nan, (ch > 3).astype(float))
    else:
        df["charlson_high"] = 0.0

    # 2. lab_score: клинический суммарный балл отклонений HbA1c, креатинина и гемоглобина
    hba1c_col = pick_col(df, ["hba1c", "HbA1c", "a1c"])
    creat_col = pick_col(df, ["creatinine", "serum_creatinine"])
    hb_col = pick_col(df, ["haemoglobin", "hemoglobin", "hb"])

    score = pd.Series(0.0, index=df.index)
    if hba1c_col:
        v = pd.to_numeric(df[hba1c_col], errors="coerce")
        score = score + ((v - 5.7) / 1.5).clip(lower=0).fillna(0.0)
    if creat_col:
        v = pd.to_numeric(df[creat_col], errors="coerce")
        score = score + ((v - 1.1) / 0.5).clip(lower=0).fillna(0.0)
    if hb_col:
        v = pd.to_numeric(df[hb_col], errors="coerce")
        score = score + ((12.5 - v) / 2.0).clip(lower=0).fillna(0.0)
    df["lab_score"] = score

    # 3. age_group: категоризация возраста по клиническим интервалам
    age_col = pick_col(df, ["age", "patient_age"])
    if age_col:
        age = pd.to_numeric(df[age_col], errors="coerce")
        binned = pd.cut(
            age,
            bins=[-1, 30, 45, 60, 75, 120],
            labels=["0-30", "31-45", "46-60", "61-75", "76+"],
        )
        df["age_group"] = binned.astype(object).where(~age.isna(), np.nan)
    else:
        df["age_group"] = "unknown"

    return df


def select_feature_columns(df: pd.DataFrame, include_engineered: bool = True):
    """Автоматически отбирает допустимые числовые и категориальные признаки без утечек."""
    df_tmp = add_features(df.head(50)) if include_engineered else df.head(50).copy()

    exclude_exact = {
        "admission_id", "patient_id", "hospital_id", "visit_id", "encounter_id",
        "admit_date", "admission_date", "date_of_admission", "date",
        "hospital_name", "city", "state",
    }
    engineered = {"charlson_high", "lab_score", "age_group"}

    num_cols, cat_cols = [], []
    for col in df_tmp.columns:
        low = col.lower()
        if not include_engineered and col in engineered:
            continue
        if low in exclude_exact or low.endswith("_id"):
            continue
        if any(re.search(kw, low) for kw in LEAKAGE_KEYWORDS):
            continue
        if "date" in low:
            continue

        if pd.api.types.is_numeric_dtype(df_tmp[col]) or pd.api.types.is_bool_dtype(df_tmp[col]):
            num_cols.append(col)
        else:
            cat_cols.append(col)

    return num_cols, cat_cols


def make_pipeline(model, num_cols: list, cat_cols: list, use_engineered: bool = True, scale_num: bool = True) -> Pipeline:
    """Объединяет генерацию признаков, импутацию, кодирование, масштабирование и модель."""
    num_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale_num:
        num_steps.append(("scale", StandardScaler()))
    numeric = Pipeline(num_steps)

    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("encode", OneHotEncoder(handle_unknown="ignore", max_categories=35, sparse_output=False)),
    ])

    prep = ColumnTransformer(
        transformers=[
            ("num", numeric, num_cols),
            ("cat", categorical, cat_cols),
        ],
        remainder="drop",
    )

    steps = []
    if use_engineered:
        steps.append(("features", FunctionTransformer(add_features)))
    steps.extend([("prep", prep), ("model", model)])
    return Pipeline(steps)