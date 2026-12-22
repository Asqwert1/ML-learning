import os
import sys
import json
import argparse
from datetime import date

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, recall_score
from sklearn.model_selection import StratifiedShuffleSplit

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.features import clean, make_pipeline
from src.train import make_logreg
from src.storage import connect

RANDOM_STATE = 42


def rollback_to_previous():
    cur_path = os.path.join(ROOT_DIR, "models", "current.json")
    with open(cur_path, "r", encoding="utf-8") as f:
        cur = json.load(f)
    with open(os.path.join(ROOT_DIR, cur["info_path"]), "r", encoding="utf-8") as f:
        info = json.load(f)
    prev = info.get("previous")
    if not prev:
        print("Откат невозможен: предыдущая версия не указана.")
        return
    new_cur = {
        "current_version": prev,
        "model_path": f"models/model_{prev}.joblib",
        "info_path": f"models/model_{prev}.json",
    }
    with open(cur_path, "w", encoding="utf-8") as f:
        json.dump(new_cur, f, ensure_ascii=False, indent=2)
    print(f"Выполнен откат с версии {cur['current_version']} на версию {prev} (без переобучения).")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rollback", action="store_true", help="Откатить действующую модель к предыдущей версии")
    args = parser.parse_args()
    if args.rollback:
        rollback_to_previous()
        return

    cur_path = os.path.join(ROOT_DIR, "models", "current.json")
    with open(cur_path, "r", encoding="utf-8") as f:
        cur = json.load(f)
    cur_ver = cur["current_version"]
    cur_model = joblib.load(os.path.join(ROOT_DIR, cur["model_path"]))
    with open(os.path.join(ROOT_DIR, cur["info_path"]), "r", encoding="utf-8") as f:
        cur_info = json.load(f)
    threshold = float(cur_info["threshold"])

    with open(os.path.join(ROOT_DIR, "reports", "pr3_summary.json"), "r", encoding="utf-8") as f:
        pr3 = json.load(f)

    con = connect()
    ok_batches = pd.read_sql(
        "SELECT DISTINCT batch FROM runs WHERE status = 'ok' ORDER BY run_id",
        con,
    )["batch"].tolist()
    if not ok_batches:
        raise RuntimeError("В хранилище нет успешно обработанных порций для переобучения.")

    last_batch = ok_batches[-1]
    older_batches = ok_batches[:-1]

    train_base = pd.read_csv(os.path.join(ROOT_DIR, "data", "processed", "train.csv"))
    frames_old = [train_base]
    for b in older_batches:
        rows = con.execute("SELECT payload_json FROM raw_data WHERE batch = ?", (b,)).fetchall()
        frames_old.append(pd.DataFrame([json.loads(r[0]) for r in rows]))
    old_df = pd.concat(frames_old, ignore_index=True)

    last_rows = con.execute("SELECT payload_json FROM raw_data WHERE batch = ?", (last_batch,)).fetchall()
    last_df = pd.DataFrame([json.loads(r[0]) for r in last_rows])
    con.close()

    # Разбиваем последнюю порцию: 70% в обучение претендента, 30% — общая контрольная выборка
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.30, random_state=RANDOM_STATE)
    tr_idx, ev_idx = next(splitter.split(last_df, last_df["readmitted_30d"].astype(int)))
    last_train_df = last_df.iloc[tr_idx].copy()
    eval_df = last_df.iloc[ev_idx].copy()

    # Сборка обучающего пула с повышенным весом для свежей порции (адаптация к новым условиям)
    old_df = clean(old_df)
    last_train_df = clean(last_train_df)
    full_train = pd.concat([old_df, last_train_df], ignore_index=True)
    weights = np.concatenate([
        np.ones(len(old_df), dtype=float),
        np.full(len(last_train_df), 8.0, dtype=float),
    ])

    target_col = cur_info["target_col"]
    X_full = full_train.drop(columns=[target_col])
    y_full = full_train[target_col].astype(int)

    X_eval = eval_df.drop(columns=[target_col])
    y_eval = eval_df[target_col].astype(int)

    # Обучение претендента (с теми же гиперпараметрами L1, C=0.1)
    best_lr = pr3["best_lr_params"]
    cand_pipe = make_pipeline(
        make_logreg(best_lr["penalty"], best_lr["C"], class_weight=best_lr["class_weight"]),
        pr3["num_cols"],
        pr3["cat_cols"],
        use_engineered=True,
        scale_num=True,
    )
    cand_pipe.fit(X_full, y_full, model__sample_weight=weights)

    # Сравнение на общих 30% последней порции
    cur_prob = cur_model.predict_proba(X_eval)[:, 1]
    cand_prob = cand_pipe.predict_proba(X_eval)[:, 1]

    cur_auc = float(roc_auc_score(y_eval, cur_prob))
    cand_auc = float(roc_auc_score(y_eval, cand_prob))

    actual_rate = float(y_eval.mean())
    cur_calib = float(abs(cur_prob.mean() - actual_rate))
    cand_calib = float(abs(cand_prob.mean() - actual_rate))

    cur_rec = float(recall_score(y_eval, (cur_prob >= threshold).astype(int), zero_division=0))
    cand_rec = float(recall_score(y_eval, (cand_prob >= threshold).astype(int), zero_division=0))

    print(f"Сравнение на 30% порции '{last_batch}' ({len(eval_df)} записей, факт реадмиссий {actual_rate*100:.2f}%):")
    print(f"  Действующая ({cur_ver}): ROC-AUC = {cur_auc:.4f}, Recall = {cur_rec:.4f}, |прогноз - факт| = {cur_calib*100:.2f} п.п.")
    print(f"  Претендент:          ROC-AUC = {cand_auc:.4f}, Recall = {cand_rec:.4f}, |прогноз - факт| = {cand_calib*100:.2f} п.п.")

    # Правило замены: ROC-AUC не хуже более чем на 0.01 и расхождение прогноза с фактом меньше
    replace = (cand_auc >= cur_auc - 0.01) and (cand_calib < cur_calib)
    if replace:
        ver_num = int(cur_ver.lstrip("v")) + 1
        new_ver = f"v{ver_num}"
        new_model_rel = f"models/model_{new_ver}.joblib"
        new_info_rel = f"models/model_{new_ver}.json"

        joblib.dump(cand_pipe, os.path.join(ROOT_DIR, new_model_rel))
        new_info = {
            **cur_info,
            "version": new_ver,
            "previous": cur_ver,
            "trained": str(date.today()),
            "data": f"train.csv + {ok_batches} (свежей порции присвоен вес 8.0)",
            "eval_batch": last_batch,
            "eval_roc_auc": round(cand_auc, 4),
            "eval_calib_diff_pp": round(cand_calib * 100, 2),
        }
        with open(os.path.join(ROOT_DIR, new_info_rel), "w", encoding="utf-8") as f:
            json.dump(new_info, f, ensure_ascii=False, indent=2)
        with open(cur_path, "w", encoding="utf-8") as f:
            json.dump({"current_version": new_ver, "model_path": new_model_rel, "info_path": new_info_rel}, f, ensure_ascii=False, indent=2)
        print(f"Правило замены ВЫПОЛНЕНО: действующей назначена модель {new_ver} (previous: {cur_ver}).")
    else:
        print(f"Правило замены НЕ выполнено: сохранена действующая модель {cur_ver}.")


if __name__ == "__main__":
    main()