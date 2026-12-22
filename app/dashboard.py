import os
import sys
import json
import sqlite3
import pandas as pd
import altair as alt
import streamlit as st

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.storage import DB_PATH

st.set_page_config(page_title="Анализ вероятности госпитализации", layout="wide")
st.markdown(
    """
    <style>
    header[data-testid="stHeader"] { display: none; }
    div[data-testid="stDecoration"] { display: none; }
    .block-container { padding-top: 1.0rem; padding-bottom: 0.5rem; max-width: 1180px; }
    [data-testid="stVerticalBlock"] { gap: 0.8rem; }
    </style>
    """,
    unsafe_allow_html=True,
)
st.markdown("### Система анализа вероятности повторной госпитализации пациентов")

if not os.path.isfile(DB_PATH):
    st.warning("База данных ещё пуста. Запустите python src/process_batch.py <файл_порции>.")
    st.stop()

con = sqlite3.connect(DB_PATH)
runs = pd.read_sql("SELECT * FROM runs ORDER BY run_id", con)
hist_raw = pd.read_sql("SELECT * FROM metrics_history", con)
preds = pd.read_sql("SELECT * FROM predictions", con)
raw_df = pd.read_sql(
    "SELECT batch, admission_id, patient_id, los_days, charlson_index, comorbidity_count, age, ward_type FROM raw_data",
    con,
)
con.close()

if hist_raw.empty:
    st.warning("Нет обработанных порций.")
    st.stop()

ok_runs = runs[runs["status"] == "ok"].drop_duplicates(subset=["batch"], keep="last")
ok_order = ok_runs["batch"].tolist()

hist = hist_raw.pivot(index="batch", columns="metric", values="value")
hist = hist.reindex([b for b in ok_order if b in hist.index])
hist["batch"] = hist.index

last_run = runs.iloc[-1]
cur = hist.iloc[-1]
prev = hist.iloc[-2] if len(hist) >= 2 else cur

with open(os.path.join(ROOT_DIR, "models", "current.json"), "r", encoding="utf-8") as f:
    cur_ver = json.load(f)["current_version"]

st.caption(
    f"Последнее обновление: {hist.index[-1]} | время: {last_run['started_at']} | "
    f"записей: {int(cur.get('n_rows', 0))} | статус: {last_run['status']} | действующая модель: {cur_ver}"
)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Выписок в порции", f"{int(cur.get('n_rows', 0))}")
c2.metric(
    "Доля в зоне риска",
    f"{cur.get('risk_share', 0):.1%}",
    f"{(cur.get('risk_share', 0) - prev.get('risk_share', 0)) * 100:+.1f} п. п.",
    delta_color="inverse",
)
c3.metric(
    "Ожидаемо реадмиссий, чел.",
    f"{int(round(cur.get('expected_readmissions', 0)))}",
    f"{int(round(cur.get('expected_readmissions', 0) - prev.get('expected_readmissions', 0))):+d}",
    delta_color="inverse",
)
c4.metric(
    "Средний прогнозный риск",
    f"{cur.get('mean_prob', 0):.1%}",
    f"{(cur.get('mean_prob', 0) - prev.get('mean_prob', 0)) * 100:+.1f} п. п.",
    delta_color="inverse",
)

retrain_needed = False
if len(hist) >= 2 and (cur.get("risk_share", 0) - prev.get("risk_share", 0)) * 100 > 5.0:
    st.warning("Доля пациентов в зоне риска выросла более чем на 5 п. п. относительно предыдущей порции.")

psi_alerts = []
for psi_col, label in [("psi_comorbidity_count", "comorbidity_count"), ("psi_los_days", "los_days")]:
    if psi_col in cur and cur[psi_col] > 0.25:
        psi_alerts.append(f"{label}: PSI = {cur[psi_col]:.3f}")
        retrain_needed = True
if psi_alerts:
    st.warning(f"Существенный сдвиг распределения признаков (> 0,25): {', '.join(psi_alerts)}")

if cur.get("hba1c_na_share", 0) > 0.15:
    st.warning(f"Повышенная доля пропусков HbA1c ({cur['hba1c_na_share']:.1%} > 15%): проверьте выгрузку ЭМК.")

if "roc_auc" in cur and pd.notna(cur["roc_auc"]) and cur["roc_auc"] < 0.73:
    st.warning(f"ROC-AUC ({cur['roc_auc']:.3f}) ниже порога 0,73.")
    retrain_needed = True

if "recall" in cur and pd.notna(cur["recall"]) and cur["recall"] < 0.70:
    st.warning(f"Полнота ({cur['recall']:.3f}) ниже порога 0,70.")
    retrain_needed = True

if retrain_needed:
    st.error("Сработало правило переобучения модели: запустите python src/retrain.py")

col_l, col_r = st.columns(2)
with col_l:
    st.markdown("**Динамика показателей по порциям**")
    cols_left = [c for c in ["risk_share", "actual_rate"] if c in hist.columns]
    df_l = hist[["batch"] + cols_left].melt("batch", var_name="Показатель", value_name="Значение")
    df_l["Показатель"] = df_l["Показатель"].replace({
        "risk_share": "доля в зоне риска",
        "actual_rate": "фактическая доля реадмиссий",
    })
    ch_l = (
        alt.Chart(df_l)
        .mark_line(point=True)
        .encode(
            x=alt.X("batch:N", sort=list(hist["batch"]), title="Порция", axis=alt.Axis(labelAngle=-15)),
            y=alt.Y("Значение:Q", title="Доля", scale=alt.Scale(domain=[0, 0.8])),
            color=alt.Color("Показатель:N", legend=alt.Legend(orient="top", columns=2, title=None, labelLimit=300)),
        )
        .properties(height=250)
    )
    st.altair_chart(ch_l, use_container_width=True)

with col_r:
    st.markdown("**Качество модели и дрейф данных**")
    cols_right = [c for c in ["roc_auc", "recall", "psi_comorbidity_count", "psi_los_days"] if c in hist.columns]
    df_r = hist[["batch"] + cols_right].melt("batch", var_name="Метрика", value_name="Значение")
    df_r["Метрика"] = df_r["Метрика"].replace({
        "roc_auc": "ROC-AUC",
        "recall": "Полнота",
        "psi_comorbidity_count": "PSI: comorbidity_count",
        "psi_los_days": "PSI: los_days",
    })
    ch_r = (
        alt.Chart(df_r)
        .mark_line(point=True)
        .encode(
            x=alt.X("batch:N", sort=list(hist["batch"]), title="Порция", axis=alt.Axis(labelAngle=-15)),
            y=alt.Y("Значение:Q", title="Значение", scale=alt.Scale(domain=[0, 1.15])),
            color=alt.Color("Метрика:N", legend=alt.Legend(orient="top", columns=2, title=None, labelLimit=300)),
        )
        .properties(height=250)
    )
    st.altair_chart(ch_r, use_container_width=True)
    
st.markdown(f"**Пациенты с наибольшим риском повторной госпитализации ({hist.index[-1]})**")
last_batch_name = hist.index[-1]
top_p = (
    preds[preds["batch"] == last_batch_name]
    .merge(raw_df[raw_df["batch"] == last_batch_name], on=["batch", "admission_id", "patient_id"], how="left")
    .sort_values("probability", ascending=False)
    .head(5)
)
top_p = top_p[["admission_id", "patient_id", "probability", "los_days", "charlson_index", "comorbidity_count", "age", "ward_type"]]
top_p.columns = ["Госпитализация", "Пациент", "Вероятность", "Длит., дн.", "Чарльсон", "Сопут. бол.", "Возраст", "Отделение"]
top_p["Вероятность"] = top_p["Вероятность"].round(3)
st.dataframe(top_p, use_container_width=True, hide_index=True, height=215)