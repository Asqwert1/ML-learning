import os
import sys
import json
import time
import inspect
import warnings
from datetime import date

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedGroupKFold, cross_validate, GridSearchCV
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, recall_score

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.features import clean, add_features, pick_col, select_feature_columns, make_pipeline

RANDOM_STATE = 42


def make_logreg(penalty: str, C: float, class_weight=None):
    sig = inspect.signature(LogisticRegression.__init__).parameters
    solver = "liblinear" if penalty == "l1" else "lbfgs"
    if "penalty" in sig:
        return LogisticRegression(
            penalty=penalty, C=C, solver=solver, class_weight=class_weight, max_iter=1500, random_state=RANDOM_STATE
        )
    l1_ratio = 1.0 if penalty == "l1" else 0.0
    return LogisticRegression(
        l1_ratio=l1_ratio, C=C, solver=solver, class_weight=class_weight, max_iter=1500, random_state=RANDOM_STATE
    )


def evaluate_cv(pipe, X, y, groups, cv, name: str, params_str: str) -> dict:
    scoring = {
        "roc_auc": "roc_auc",
        "pr_auc": "average_precision",
        "f1": "f1",
        "recall": "recall",
    }
    t0 = time.perf_counter()
    res = cross_validate(pipe, X, y, groups=groups, cv=cv, scoring=scoring, n_jobs=1)
    elapsed = time.perf_counter() - t0
    return {
        "model": name,
        "params": params_str,
        "roc_auc_mean": float(np.mean(res["test_roc_auc"])),
        "roc_auc_std": float(np.std(res["test_roc_auc"])),
        "pr_auc_mean": float(np.mean(res["test_pr_auc"])),
        "f1_mean": float(np.mean(res["test_f1"])),
        "recall_mean": float(np.mean(res["test_recall"])),
        "fit_time_sec": float(elapsed / cv.get_n_splits()),
        "date": str(date.today()),
    }


def evaluate_rule_cv(X, y, groups, cv, charlson_col: str, los_col: str) -> dict:
    """Простое предметное правило: индекс Чарльсона > 3 или (Чарльсон >= 2 и длительность >= 7 дн.)."""
    ch = pd.to_numeric(X[charlson_col], errors="coerce").fillna(0)
    los = pd.to_numeric(X[los_col], errors="coerce").fillna(0)
    rule_score = ((ch > 3) | ((ch >= 2) & (los >= 7))).astype(int)

    aucs, prs, f1s, recs = [], [], [], []
    for _, val_idx in cv.split(X, y, groups):
        yt = y.iloc[val_idx]
        yp = rule_score.iloc[val_idx]
        aucs.append(roc_auc_score(yt, yp))
        prs.append(average_precision_score(yt, yp))
        f1s.append(f1_score(yt, yp, zero_division=0))
        recs.append(recall_score(yt, yp, zero_division=0))

    return {
        "model": f"Правило: {charlson_col} > 3 или ({charlson_col} >= 2 и {los_col} >= 7)",
        "params": "rule",
        "roc_auc_mean": float(np.mean(aucs)),
        "roc_auc_std": float(np.std(aucs)),
        "pr_auc_mean": float(np.mean(prs)),
        "f1_mean": float(np.mean(f1s)),
        "recall_mean": float(np.mean(recs)),
        "fit_time_sec": 0.0,
        "date": str(date.today()),
    }


def main():
    os.makedirs(os.path.join(ROOT_DIR, "models"), exist_ok=True)
    os.makedirs(os.path.join(ROOT_DIR, "reports"), exist_ok=True)
    os.makedirs(os.path.join(ROOT_DIR, "diagrams"), exist_ok=True)

    hist_path = os.path.join(ROOT_DIR, "data", "processed", "history.csv")
    if not os.path.isfile(hist_path):
        raise FileNotFoundError(
         f"Не найден файл {hist_path}. Сначала выполните подготовку данных: python src/split_batches.py."
        )

    print("1. Загрузка и групповое разбиение исходной выборки (80% train / 20% test по patient_id)...")
    raw_hist = pd.read_csv(hist_path)
    df = clean(raw_hist)

    target_col = pick_col(df, ["readmitted_30d", "readmitted_30_days", "readmitted", "target"], required=True)
    pat_col = pick_col(df, ["patient_id", "pat_id", "subject_id"], required=True)
    charlson_col = pick_col(df, ["charlson_comorbidity_index", "charlson_index", "charlson", "cci"], required=True)
    los_col = pick_col(df, ["length_of_stay", "los_days", "los", "stay_days"], required=True)

    df = df.dropna(subset=[target_col, pat_col]).copy()
    df[target_col] = pd.to_numeric(df[target_col], errors="coerce").astype(int)

    outer_cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    train_idx, test_idx = next(outer_cv.split(df, df[target_col], df[pat_col]))
    train_df = df.iloc[train_idx].reset_index(drop=True)
    test_df = df.iloc[test_idx].reset_index(drop=True)

    # Проверка отсутствия пересечения пациентов между train и test
    overlap = set(train_df[pat_col]).intersection(set(test_df[pat_col]))
    assert len(overlap) == 0, f"Обнаружена утечка пациентов: {len(overlap)}"

    train_df.to_csv(os.path.join(ROOT_DIR, "data", "processed", "train.csv"), index=False)
    test_df.to_csv(os.path.join(ROOT_DIR, "data", "processed", "test.csv"), index=False)

    X_train = train_df.drop(columns=[target_col])
    y_train = train_df[target_col]
    groups_train = train_df[pat_col]

    num_cols, cat_cols = select_feature_columns(X_train, include_engineered=True)
    num_base, cat_base = select_feature_columns(X_train, include_engineered=False)

    print(f"   Train: {len(train_df)} записей ({y_train.mean()*100:.2f}% реадмиссий), Test (отложен): {len(test_df)}")
    print(f"   Числовые признаки ({len(num_cols)}): {num_cols}")
    print(f"   Категориальные признаки ({len(cat_cols)}): {cat_cols}")

    # Проверка повторяемости пайплайна
    print("2. Проверка повторяемости пайплайна...")
    prep_only = make_pipeline(DummyClassifier(), num_cols, cat_cols)[:-1]
    M1 = prep_only.fit_transform(X_train.head(500), y_train.head(500))
    M2 = prep_only.fit_transform(X_train.head(500), y_train.head(500))
    reproducible = bool(np.allclose(M1, M2, equal_nan=True))
    print(f"   Два последовательных запуска дали идентичную матрицу ({M1.shape}): {reproducible}")

    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    experiments = []

    # 3. Базовые решения
    print("3. Оценка базовых решений...")
    experiments.append(
        evaluate_cv(make_pipeline(DummyClassifier(strategy="most_frequent"), num_cols, cat_cols), X_train, y_train, groups_train, cv, "Наиболее частый класс", "most_frequent")
    )
    experiments.append(evaluate_rule_cv(X_train, y_train, groups_train, cv, charlson_col, los_col))

    # 4. Линейные модели: исследование силы регуляризации L1 и L2
    print("4. Исследование регуляризации L1 и L2 (логистическая регрессия)...")
    c_grid = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0]
    reg_results = {"C": c_grid, "l1_auc": [], "l2_auc": [], "l1_nz": [], "l2_nz": []}

    best_l1_auc, best_l1_C = -1.0, 1.0
    best_l2_auc, best_l2_C = -1.0, 1.0

    for pen in ("l1", "l2"):
        for c_val in c_grid:
            pipe = make_pipeline(make_logreg(pen, c_val), num_cols, cat_cols)
            res = cross_validate(pipe, X_train, y_train, groups=groups_train, cv=cv, scoring="roc_auc", n_jobs=1)
            auc_mean = float(np.mean(res["test_score"]))

            # Число ненулевых коэффициентов на полном train_df
            pipe.fit(X_train, y_train)
            coefs = pipe.named_steps["model"].coef_.ravel()
            nz = int(np.sum(np.abs(coefs) > 1e-6))

            reg_results[f"{pen}_auc"].append(auc_mean)
            reg_results[f"{pen}_nz"].append(nz)
            if pen == "l1" and auc_mean > best_l1_auc:
                best_l1_auc, best_l1_C = auc_mean, c_val
            if pen == "l2" and auc_mean > best_l2_auc:
                best_l2_auc, best_l2_C = auc_mean, c_val

    # График 3.1: Влияние регуляризации
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3), dpi=300)
    axes[0].plot(c_grid, reg_results["l1_auc"], marker="o", color="#DD8452", label="L1")
    axes[0].plot(c_grid, reg_results["l2_auc"], marker="o", color="#4C72B0", label="L2")
    axes[0].set_xscale("log")
    axes[0].set_xlabel("C (обратная сила регуляризации)")
    axes[0].set_ylabel("ROC-AUC (кросс-валидация)")
    axes[0].set_title("Качество при разной силе регуляризации")
    axes[0].legend(frameon=False)
    axes[0].grid(alpha=0.25)
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)

    axes[1].plot(c_grid, reg_results["l1_nz"], marker="o", color="#DD8452", label="L1")
    axes[1].plot(c_grid, reg_results["l2_nz"], marker="o", color="#4C72B0", label="L2")
    axes[1].set_xscale("log")
    axes[1].set_xlabel("C (обратная сила регуляризации)")
    axes[1].set_ylabel("Ненулевых коэффициентов, шт.")
    axes[1].set_title("Отбор признаков при регуляризации")
    axes[1].legend(frameon=False)
    axes[1].grid(alpha=0.25)
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)
    plt.tight_layout()
    fig.savefig(os.path.join(ROOT_DIR, "diagrams", "pr3_reg_l1_l2.png"), dpi=300, facecolor="white", bbox_inches="tight")
    plt.close(fig)

    l2_row = evaluate_cv(make_pipeline(make_logreg("l2", best_l2_C), num_cols, cat_cols), X_train, y_train, groups_train, cv, f"Логистическая регрессия, L2 (C = {best_l2_C})", f"penalty=l2, C={best_l2_C}")
    l1_row = evaluate_cv(make_pipeline(make_logreg("l1", best_l1_C), num_cols, cat_cols), X_train, y_train, groups_train, cv, f"Логистическая регрессия, L1 (C = {best_l1_C})", f"penalty=l1, C={best_l1_C}")
    experiments.extend([l2_row, l1_row])

    # Анализ коэффициентов лучшей L2 модели
    l2_pipe = make_pipeline(make_logreg("l2", best_l2_C), num_cols, cat_cols)
    l2_pipe.fit(X_train, y_train)
    feat_names = list(l2_pipe.named_steps["prep"].get_feature_names_out())
    l2_coefs = l2_pipe.named_steps["model"].coef_.ravel()
    top_coef_idx = np.argsort(np.abs(l2_coefs))[::-1][:10]
    top_coefs = [(feat_names[i], float(l2_coefs[i])) for i in top_coef_idx]

    # 5. Другие модели классификации и глубина дерева решений
    print("5. Обучение kNN, наивного Байеса, дерева решений (глубина 1..15)...")
    experiments.append(
        evaluate_cv(make_pipeline(KNeighborsClassifier(n_neighbors=25, n_jobs=-1), num_cols, cat_cols), X_train, y_train, groups_train, cv, "k ближайших соседей (k = 25)", "n_neighbors=25")
    )
    experiments.append(
        evaluate_cv(make_pipeline(GaussianNB(), num_cols, cat_cols), X_train, y_train, groups_train, cv, "Наивный байесовский классификатор", "GaussianNB")
    )

    depths = list(range(1, 16))
    tree_train_aucs, tree_val_aucs = [], []
    for d in depths:
        t_pipe = make_pipeline(DecisionTreeClassifier(max_depth=d, min_samples_leaf=20, random_state=RANDOM_STATE), num_cols, cat_cols, scale_num=False)
        res = cross_validate(t_pipe, X_train, y_train, groups=groups_train, cv=cv, scoring="roc_auc", return_train_score=True, n_jobs=1)
        tree_train_aucs.append(float(np.mean(res["train_roc_auc"] if "train_roc_auc" in res else res["train_score"])))
        tree_val_aucs.append(float(np.mean(res["test_score"])))

    best_depth = depths[int(np.argmax(tree_val_aucs))]

    # График 3.2: Глубина дерева решений
    fig, ax = plt.subplots(figsize=(7.5, 4.4), dpi=300)
    ax.plot(depths, tree_train_aucs, marker="o", color="#4C72B0", label="обучающие данные")
    ax.plot(depths, tree_val_aucs, marker="o", color="#DD8452", label="проверочные данные (CV)")
    ax.axvline(best_depth, color="gray", linestyle="--", lw=1.2)
    ax.set_xlabel("Максимальная глубина дерева")
    ax.set_ylabel("ROC-AUC")
    ax.set_title("Зависимость качества дерева решений от глубины")
    ax.legend(frameon=False)
    ax.grid(alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    fig.savefig(os.path.join(ROOT_DIR, "diagrams", "pr3_tree_depth.png"), dpi=300, facecolor="white", bbox_inches="tight")
    plt.close(fig)

    experiments.append(
        evaluate_cv(make_pipeline(DecisionTreeClassifier(max_depth=best_depth, min_samples_leaf=20, random_state=RANDOM_STATE), num_cols, cat_cols, scale_num=False), X_train, y_train, groups_train, cv, f"Дерево решений (глубина {best_depth})", f"max_depth={best_depth}, min_samples_leaf=20")
    )
    experiments.append(
        evaluate_cv(make_pipeline(DecisionTreeClassifier(max_depth=None, random_state=RANDOM_STATE), num_cols, cat_cols, scale_num=False), X_train, y_train, groups_train, cv, "Дерево решений без ограничения глубины", "max_depth=None")
    )

    # 6. Ансамбли: случайный лес и градиентный бустинг
    print("6. Обучение ансамблей (случайный лес и градиентный бустинг)...")
    experiments.append(
        evaluate_cv(
            make_pipeline(RandomForestClassifier(n_estimators=150, max_depth=12, min_samples_leaf=20, n_jobs=-1, random_state=RANDOM_STATE), num_cols, cat_cols, scale_num=False),
            X_train, y_train, groups_train, cv,
            "Случайный лес (150 деревьев)", "n_estimators=150, max_depth=12, min_samples_leaf=20",
        )
    )
    gb_default_row = evaluate_cv(
        make_pipeline(HistGradientBoostingClassifier(random_state=RANDOM_STATE), num_cols, cat_cols, scale_num=False),
        X_train, y_train, groups_train, cv,
        "Градиентный бустинг (по умолчанию)", "default",
    )
    experiments.append(gb_default_row)

    # 7. Оценка пользы новых признаков
    print("7. Оценка пользы новых признаков (исходные vs расширенные)...")
    lr_no_feat = evaluate_cv(make_pipeline(make_logreg("l2", best_l2_C), num_base, cat_base, use_engineered=False), X_train, y_train, groups_train, cv, "LR_no_feat", "")
    gb_no_feat = evaluate_cv(make_pipeline(HistGradientBoostingClassifier(random_state=RANDOM_STATE), num_base, cat_base, use_engineered=False, scale_num=False), X_train, y_train, groups_train, cv, "GB_no_feat", "")

    # 8. Подбор гиперпараметров для 2 лучших моделей (Градиентный бустинг и Логистическая регрессия)
    print("8. Подбор гиперпараметров для градиентного бустинга и логистической регрессии...")
    gb_pipe = make_pipeline(HistGradientBoostingClassifier(random_state=RANDOM_STATE), num_cols, cat_cols, scale_num=False)
    gb_grid = {
        "model__learning_rate": [0.03, 0.05, 0.1],
        "model__max_depth": [3, 5, None],
        "model__max_iter": [150, 300],
        "model__min_samples_leaf": [20, 50],
    }
    gs_gb = GridSearchCV(gb_pipe, gb_grid, cv=cv, scoring="roc_auc", n_jobs=-1, refit=False)
    gs_gb.fit(X_train, y_train, groups=groups_train)
    best_gb_params = {k.replace("model__", ""): v for k, v in gs_gb.best_params_.items()}

    gb_tuned_row = evaluate_cv(
        make_pipeline(HistGradientBoostingClassifier(**best_gb_params, random_state=RANDOM_STATE), num_cols, cat_cols, scale_num=False),
        X_train, y_train, groups_train, cv,
        "Градиентный бустинг (после подбора)", str(best_gb_params),
    )
    experiments.append(gb_tuned_row)

    lr_grid_rows = []
    best_lr_tuned_auc = -1.0
    best_lr_params = {"penalty": "l2", "C": best_l2_C, "class_weight": None}
    for pen in ("l1", "l2"):
        for c_v in (0.01, 0.1, 1.0, 10.0):
            for cw in (None, "balanced"):
                p = make_pipeline(make_logreg(pen, c_v, class_weight=cw), num_cols, cat_cols)
                r = cross_validate(p, X_train, y_train, groups=groups_train, cv=cv, scoring="roc_auc", n_jobs=1)
                m_auc = float(np.mean(r["test_score"]))
                lr_grid_rows.append((pen, c_v, cw, m_auc))
                if m_auc > best_lr_tuned_auc:
                    best_lr_tuned_auc = m_auc
                    best_lr_params = {"penalty": pen, "C": c_v, "class_weight": cw}

    lr_tuned_row = evaluate_cv(
        make_pipeline(make_logreg(best_lr_params["penalty"], best_lr_params["C"], class_weight=best_lr_params["class_weight"]), num_cols, cat_cols),
        X_train, y_train, groups_train, cv,
        "Логистическая регрессия (после подбора)", str(best_lr_params),
    )
    experiments.append(lr_tuned_row)

    # Сохранение таблицы экспериментов
    exp_df = pd.DataFrame(experiments)
    exp_df.to_csv(os.path.join(ROOT_DIR, "reports", "experiments.csv"), index=False)

    # График 3.3: Сравнение моделей по ROC-AUC
    plot_df = exp_df.sort_values("roc_auc_mean", ascending=True)
    fig, ax = plt.subplots(figsize=(9.5, 5.2), dpi=300)
    y_pos = np.arange(len(plot_df))
    bars = ax.barh(y_pos, plot_df["roc_auc_mean"], xerr=plot_df["roc_auc_std"], color="#4C72B0", height=0.6, capsize=3)
    for idx, (val, std) in enumerate(zip(plot_df["roc_auc_mean"], plot_df["roc_auc_std"])):
        ax.text(val + std + 0.008, idx, f"{val:.3f}", va="center", ha="left", fontsize=8.5)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(plot_df["model"], fontsize=8.8)
    ax.set_xlim(0.45, min(1.02, plot_df["roc_auc_mean"].max() + 0.08))
    ax.set_xlabel("ROC-AUC (среднее по 5 блокам групповой CV)")
    ax.set_title("Сравнение моделей по ROC-AUC")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    fig.savefig(os.path.join(ROOT_DIR, "diagrams", "pr3_models_comparison.png"), dpi=300, facecolor="white", bbox_inches="tight")
    plt.close(fig)

    # 9. Выбор итоговой модели по правилу (порог различимости 0.005: при разнице < 0.005 выбирается более простая)
    candidates = [gb_tuned_row, lr_tuned_row, l2_row]
    max_auc = max(c["roc_auc_mean"] for c in candidates)
    close_to_best = [c for c in candidates if max_auc - c["roc_auc_mean"] < 0.005]
    # Логистическая регрессия считается проще и быстрее ансамбля
    lr_close = [c for c in close_to_best if "Логистическая" in c["model"]]
    winner_row = lr_close[0] if lr_close else max(candidates, key=lambda c: c["roc_auc_mean"])

    if "Логистическая" in winner_row["model"]:
        final_model_est = make_logreg(best_lr_params["penalty"], best_lr_params["C"], class_weight=best_lr_params["class_weight"])
        final_pipe = make_pipeline(final_model_est, num_cols, cat_cols, use_engineered=True, scale_num=True)
    else:
        final_model_est = HistGradientBoostingClassifier(**best_gb_params, random_state=RANDOM_STATE)
        final_pipe = make_pipeline(final_model_est, num_cols, cat_cols, use_engineered=True, scale_num=False)

    print(f"9. Обучение итоговой модели на всей обучающей выборке: {winner_row['model']}...")
    final_pipe.fit(X_train, y_train)
    joblib.dump(final_pipe, os.path.join(ROOT_DIR, "models", "model_v1.joblib"))

    model_info = {
        "version": "v1",
        "trained": str(date.today()),
        "data": "data/processed/history.csv (train 80% StratifiedGroupKFold по patient_id)",
        "algorithm": winner_row["model"],
        "params": winner_row["params"],
        "cv_roc_auc": round(winner_row["roc_auc_mean"], 4),
        "cv_pr_auc": round(winner_row["pr_auc_mean"], 4),
        "cv_recall": round(winner_row["recall_mean"], 4),
        "num_cols": num_cols,
        "cat_cols": cat_cols,
        "target_col": target_col,
        "random_state": RANDOM_STATE,
    }
    with open(os.path.join(ROOT_DIR, "models", "model_v1.json"), "w", encoding="utf-8") as f:
        json.dump(model_info, f, ensure_ascii=False, indent=2)
    with open(os.path.join(ROOT_DIR, "models", "current.json"), "w", encoding="utf-8") as f:
        json.dump({"current_version": "v1", "model_path": "models/model_v1.joblib", "info_path": "models/model_v1.json"}, f, ensure_ascii=False, indent=2)

    summary = {
        "train_rows": len(train_df),
        "test_rows": len(test_df),
        "pos_rate_pct": round(float(y_train.mean() * 100), 2),
        "num_cols": num_cols,
        "cat_cols": cat_cols,
        "total_encoded_features": len(feat_names),
        "reproducible": reproducible,
        "reg_results": reg_results,
        "best_l1_C": best_l1_C,
        "best_l1_auc": best_l1_auc,
        "best_l2_C": best_l2_C,
        "best_l2_auc": best_l2_auc,
        "top_l2_coefs": top_coefs,
        "best_tree_depth": best_depth,
        "tree_train_max_auc": max(tree_train_aucs),
        "tree_val_best_auc": max(tree_val_aucs),
        "tree_val_last_auc": tree_val_aucs[-1],
        "feature_benefit": {
            "lr_base": lr_no_feat["roc_auc_mean"],
            "lr_ext": l2_row["roc_auc_mean"],
            "gb_base": gb_no_feat["roc_auc_mean"],
            "gb_ext": gb_default_row["roc_auc_mean"],
        },
        "best_gb_params": best_gb_params,
        "best_lr_params": best_lr_params,
        "winner": winner_row,
    }
    with open(os.path.join(ROOT_DIR, "reports", "pr3_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\n=== Сводка экспериментов (5-блочная групповая CV) ===")
    print(exp_df[["model", "roc_auc_mean", "roc_auc_std", "pr_auc_mean", "f1_mean", "recall_mean", "fit_time_sec"]].to_string(index=False))
    print(f"\nИтоговая модель: {winner_row['model']} (ROC-AUC = {winner_row['roc_auc_mean']:.3f}) сохранена в models/model_v1.joblib")


if __name__ == "__main__":
    main()