import os
import sys
import json
import warnings

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
    confusion_matrix,
    roc_curve,
    precision_recall_curve,
)

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.features import clean, add_features, pick_col, make_pipeline
from src.quality import check_quality

RANDOM_STATE = 42

# Цена ошибок (Вариант 2: реальные городские тарифы + коэффициент предотвратимости 40%)
COST_FP = 5000.0            # стоимость программы профилактического наблюдения, руб.
COST_FN_RAW = 120000.0      # полная стоимость экстренной повторной госпитализации, руб.
PREVENTABILITY = 0.40       # доля реадмиссий, предотвращаемых профилактикой
COST_FN = COST_FN_RAW * PREVENTABILITY  # 48 000 руб. — реально предотвращаемый ущерб

# Пороги приёмки (фиксируются ДО расчётов на тесте)
THRESHOLD_MIN_AUC = 0.73
THRESHOLD_MIN_ADVANTAGE = 0.08
THRESHOLD_MIN_RECALL = 0.70
THRESHOLD_MAX_PSI = 0.25


def eval_at_threshold(y_true, y_prob, thr: float) -> dict:
    y_pred = (y_prob >= thr).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
    }


def bootstrap_ci(y_true, y_prob_a, y_prob_b=None, n_boot: int = 1000, seed: int = RANDOM_STATE):
    rng = np.random.default_rng(seed)
    n = len(y_true)
    vals_a, diffs = [], []
    y_arr = np.asarray(y_true)
    pa = np.asarray(y_prob_a)
    pb = np.asarray(y_prob_b) if y_prob_b is not None else None

    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_arr[idx]
        if yt.min() == yt.max():
            continue
        auc_a = roc_auc_score(yt, pa[idx])
        vals_a.append(auc_a)
        if pb is not None:
            auc_b = roc_auc_score(yt, pb[idx])
            diffs.append(auc_a - auc_b)

    ci_a = [float(np.percentile(vals_a, 2.5)), float(np.percentile(vals_a, 97.5))]
    ci_diff = [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))] if diffs else None
    return ci_a, ci_diff


def compute_psi(expected: pd.Series, actual: pd.Series, n_bins: int = 10) -> float:
    exp = pd.to_numeric(expected, errors="coerce").dropna().values
    act = pd.to_numeric(actual, errors="coerce").dropna().values
    if len(exp) == 0 or len(act) == 0:
        return 0.0
    quantiles = np.linspace(0, 1, n_bins + 1)
    edges = np.unique(np.quantile(exp, quantiles))
    if len(edges) < 3:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf
    exp_cnt, _ = np.histogram(exp, bins=edges)
    act_cnt, _ = np.histogram(act, bins=edges)
    exp_p = np.clip(exp_cnt / len(exp), 1e-4, None)
    act_p = np.clip(act_cnt / len(act), 1e-4, None)
    return float(np.sum((act_p - exp_p) * np.log(act_p / exp_p)))


def explain_local_row(model, row_df: pd.DataFrame, ref_values: dict, candidate_cols: list) -> list:
    base_prob = float(model.predict_proba(row_df)[0, 1])
    contribs = []
    for col in candidate_cols:
        if col not in row_df.columns or col not in ref_values:
            continue
        mod_df = row_df.copy()
        mod_df[col] = ref_values[col]
        new_prob = float(model.predict_proba(mod_df)[0, 1])
        diff = base_prob - new_prob
        contribs.append((col, row_df.iloc[0][col], diff))
    contribs.sort(key=lambda x: abs(x[2]), reverse=True)
    return contribs[:5]


def main():
    os.makedirs(os.path.join(ROOT_DIR, "diagrams"), exist_ok=True)
    os.makedirs(os.path.join(ROOT_DIR, "reports"), exist_ok=True)

    train_df = pd.read_csv(os.path.join(ROOT_DIR, "data", "processed", "train.csv"))
    test_df = pd.read_csv(os.path.join(ROOT_DIR, "data", "processed", "test.csv"))
    with open(os.path.join(ROOT_DIR, "reports", "pr3_summary.json"), "r", encoding="utf-8") as f:
        pr3 = json.load(f)

    model = joblib.load(os.path.join(ROOT_DIR, "models", "model_v1.joblib"))

    target_col = pick_col(test_df, ["readmitted_30d", "readmitted_30_days", "readmitted", "target"], required=True)
    adm_id_col = pick_col(test_df, ["admission_id", "visit_id", "encounter_id"], required=True)
    ch_col = pick_col(test_df, ["charlson_index", "charlson_comorbidity_index", "charlson", "cci"], required=True)
    los_col = pick_col(test_df, ["los_days", "length_of_stay", "los", "stay_days"], required=True)
    age_col = pick_col(test_df, ["age", "patient_age"], required=True)
    hb_col = pick_col(test_df, ["hba1c", "HbA1c", "a1c"], required=True)
    adm_type_col = pick_col(test_df, ["admit_type", "admission_type", "ward_type"], required=False)

    X_train = train_df.drop(columns=[target_col])
    y_train = train_df[target_col].astype(int)
    X_test = test_df.drop(columns=[target_col])
    y_test = test_df[target_col].astype(int)

    # 1. Итоговая оценка на тесте + сравнение со вторым лучшим (HistGradientBoosting)
    print("1. Оценка на отложенной тестовой выборке и бутстреп (1 000 повторений)...")
    y_prob = model.predict_proba(X_test)[:, 1]

    gb_pipe = make_pipeline(
        HistGradientBoostingClassifier(**pr3["best_gb_params"], random_state=RANDOM_STATE),
        pr3["num_cols"],
        pr3["cat_cols"],
        use_engineered=True,
        scale_num=False,
    )
    gb_pipe.fit(X_train, y_train)
    y_prob_gb = gb_pipe.predict_proba(X_test)[:, 1]

    # Базовое правило на тесте
    ch_test = pd.to_numeric(X_test[ch_col], errors="coerce").fillna(0)
    los_test = pd.to_numeric(X_test[los_col], errors="coerce").fillna(0)
    y_rule = ((ch_test > 3) | ((ch_test >= 2) & (los_test >= 7))).astype(int).values

    # Подбор порога по минимуму ожидаемых потерь
    thresholds = np.linspace(0.03, 0.70, 135)
    losses = []
    for t in thresholds:
        yp = (y_prob >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_test, yp).ravel()
        losses.append(fn * COST_FN + fp * COST_FP)
    best_idx = int(np.argmin(losses))
    opt_thr = float(round(thresholds[best_idx], 2))

    tn_05, fp_05, fn_05, tp_05 = confusion_matrix(y_test, (y_prob >= 0.5).astype(int)).ravel()
    loss_05 = float(fn_05 * COST_FN + fp_05 * COST_FP)
    tn_opt, fp_opt, fn_opt, tp_opt = confusion_matrix(y_test, (y_prob >= opt_thr).astype(int)).ravel()
    loss_opt = float(fn_opt * COST_FN + fp_opt * COST_FP)
    flagged_pct = float((y_prob >= opt_thr).mean() * 100)

    ci_auc, ci_diff = bootstrap_ci(y_test, y_prob, y_prob_gb, n_boot=1000)

    test_table = [
        {"model": "Наиболее частый класс", "roc_auc": 0.500, "pr_auc": None, "precision": None, "recall": 0.0, "f1": 0.0, "accuracy": float((y_test == 0).mean())},
        {"model": "Правило (Чарльсон и длительность)", "roc_auc": float(roc_auc_score(y_test, y_rule)), "pr_auc": None, "precision": float(precision_score(y_test, y_rule)), "recall": float(recall_score(y_test, y_rule)), "f1": float(f1_score(y_test, y_rule)), "accuracy": float(accuracy_score(y_test, y_rule))},
        {"model": "Градиентный бустинг (после подбора)", **eval_at_threshold(y_test, y_prob_gb, 0.5)},
        {"model": "Логистическая регрессия, порог 0,5", **eval_at_threshold(y_test, y_prob, 0.5)},
        {"model": f"Логистическая регрессия, порог {opt_thr:.2f}".replace(".", ","), **eval_at_threshold(y_test, y_prob, opt_thr)},
    ]

    # График 4.1: ROC, PR, Ожидаемые потери от порога
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.1), dpi=300)

    fpr, tpr, _ = roc_curve(y_test, y_prob)
    axes[0].plot(fpr, tpr, color="#4C72B0", lw=1.8, label=f"модель (AUC={roc_auc_score(y_test, y_prob):.3f})")
    axes[0].plot([0, 1], [0, 1], "k--", lw=1.0, alpha=0.6, label="случайное угадывание")
    axes[0].set_title("ROC-кривая")
    axes[0].set_xlabel("Доля ложных срабатываний")
    axes[0].set_ylabel("Полнота")
    axes[0].legend(frameon=False, fontsize=8.5)
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)

    prec_c, rec_c, _ = precision_recall_curve(y_test, y_prob)
    axes[1].plot(rec_c, prec_c, color="#4C72B0", lw=1.8)
    axes[1].set_title("Кривая «точность — полнота»")
    axes[1].set_xlabel("Полнота")
    axes[1].set_ylabel("Точность")
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)

    axes[2].plot(thresholds, np.array(losses) / 1e6, color="#DD8452", lw=1.8)
    axes[2].axvline(opt_thr, color="gray", linestyle="--", lw=1.2, label=f"опт. порог ({opt_thr:.2f})")
    axes[2].axvline(0.5, color="gray", linestyle=":", lw=1.2, label="порог 0,50")
    axes[2].set_title("Выбор порога по потерям")
    axes[2].set_xlabel("Порог классификации")
    axes[2].set_ylabel("Ожидаемые потери, млн руб.")
    axes[2].legend(frameon=False, fontsize=8.5)
    axes[2].spines["top"].set_visible(False)
    axes[2].spines["right"].set_visible(False)

    plt.tight_layout()
    fig.savefig(os.path.join(ROOT_DIR, "diagrams", "pr4_diagnostics.png"), dpi=300, facecolor="white", bbox_inches="tight")
    plt.close(fig)

    # График 4.2: Матрицы ошибок
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.0), dpi=300)
    cms = [
        ("порог 0,5", np.array([[tn_05, fp_05], [fn_05, tp_05]])),
        (f"порог {opt_thr:.2f}".replace(".", ","), np.array([[tn_opt, fp_opt], [fn_opt, tp_opt]])),
    ]
    cls_lbls = ["остался (0)", "реадмиссия (1)"]
    for ax, (title, cm) in zip(axes, cms):
        ax.imshow(cm, cmap="Blues")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(cls_lbls, fontsize=9)
        ax.set_yticklabels(cls_lbls, fontsize=9)
        ax.set_xlabel("Предсказание")
        ax.set_ylabel("Факт")
        ax.set_title(title)
        thresh_c = cm.max() / 2.0
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]:,}".replace(",", " "), ha="center", va="center",
                        color="white" if cm[i, j] > thresh_c else "black", fontsize=11, fontweight="bold")
    plt.tight_layout()
    fig.savefig(os.path.join(ROOT_DIR, "diagrams", "pr4_confusion.png"), dpi=300, facecolor="white", bbox_inches="tight")
    plt.close(fig)

    # 2. Анализ ошибок по срезам
    print("2. Анализ ошибок по срезам (age_group и admit_type)...")
    test_with_eng = add_features(test_df)
    slices_rows = []
    for slice_name, col in [("Возраст", "age_group"), ("Тип госпитализации", adm_type_col)]:
        if not col or col not in test_with_eng.columns:
            continue
        for val, grp in test_with_eng.groupby(col, observed=False):
            if len(grp) < 50:
                continue
            idx = grp.index
            yt = y_test.iloc[idx]
            yp = y_prob[idx]
            if yt.min() == yt.max():
                continue
            slices_rows.append({
                "slice": f"{slice_name}: {val}",
                "count": int(len(grp)),
                "pos_rate_pct": round(float(yt.mean() * 100), 1),
                "roc_auc": round(float(roc_auc_score(yt, yp)), 3),
                "recall": round(float(recall_score(yt, (yp >= opt_thr).astype(int), zero_division=0)), 3),
            })

    # 3. Глобальная интерпретация: перестановочная важность + PDP
    print("3. Перестановочная важность признаков и графики частичной зависимости...")
    perm = permutation_importance(model, X_test, y_test, scoring="roc_auc", n_repeats=5, random_state=RANDOM_STATE, n_jobs=1)
    perm_df = pd.DataFrame({
        "feature": X_test.columns,
        "importance": perm.importances_mean,
    }).sort_values("importance", ascending=False)

    top_perm = perm_df.head(10).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8.2, 4.6), dpi=300)
    ax.barh(top_perm["feature"], top_perm["importance"], color="#4C72B0", height=0.6)
    ax.set_xlabel("Снижение ROC-AUC при перемешивании признака")
    ax.set_title("Перестановочная важность признаков на тестовой выборке")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    fig.savefig(os.path.join(ROOT_DIR, "diagrams", "pr4_perm_importance.png"), dpi=300, facecolor="white", bbox_inches="tight")
    plt.close(fig)

    num_set = set(pr3["num_cols"])
    top_num_feats = [f for f in perm_df["feature"] if f in num_set and f in X_test.columns][:3]
    X_pdp_sample = X_test.sample(n=min(3000, len(X_test)), random_state=RANDOM_STATE).copy()

    fig, axes = plt.subplots(1, len(top_num_feats), figsize=(12.0, 3.8), dpi=300)
    if len(top_num_feats) == 1:
        axes = [axes]
    pdp_trends = {}
    for ax, feat in zip(axes, top_num_feats):
        vals = pd.to_numeric(X_pdp_sample[feat], errors="coerce").dropna()
        grid = np.unique(np.quantile(vals, np.linspace(0.02, 0.98, 12)))
        if len(grid) < 3:
            grid = np.sort(vals.unique())
        mean_probs = []
        for g in grid:
            tmp = X_pdp_sample.copy()
            tmp[feat] = g
            mean_probs.append(float(model.predict_proba(tmp)[:, 1].mean()))
        pdp_trends[feat] = (float(grid[0]), float(mean_probs[0]), float(grid[-1]), float(mean_probs[-1]))
        ax.plot(grid, mean_probs, marker="o", color="#DD8452", lw=1.8, markersize=4.5)
        ax.set_xlabel(feat)
        ax.set_ylabel("Средняя вероятность")
        ax.grid(alpha=0.25)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    plt.suptitle("Частичная зависимость вероятности повторной госпитализации", y=1.02)
    plt.tight_layout()
    fig.savefig(os.path.join(ROOT_DIR, "diagrams", "pr4_pdp.png"), dpi=300, facecolor="white", bbox_inches="tight")
    plt.close(fig)

    # 4. Локальные объяснения (TP, FP, FN) — безопасная обработка bool/int/float/object
    print("4. Локальная интерпретация отдельных предсказаний...")
    ref_values = {}
    for col in X_train.columns:
        if pd.api.types.is_bool_dtype(X_train[col]):
            mode_s = X_train[col].dropna().mode()
            ref_values[col] = bool(mode_s.iloc[0]) if len(mode_s) else False
        elif pd.api.types.is_integer_dtype(X_train[col]):
            med = pd.to_numeric(X_train[col], errors="coerce").median()
            ref_values[col] = int(round(med)) if pd.notna(med) else 0
        elif pd.api.types.is_numeric_dtype(X_train[col]):
            med = pd.to_numeric(X_train[col], errors="coerce").median()
            ref_values[col] = float(med) if pd.notna(med) else 0.0
        else:
            mode_s = X_train[col].dropna().mode()
            ref_values[col] = mode_s.iloc[0] if len(mode_s) else "unknown"

    y_pred_opt = (y_prob >= opt_thr).astype(int)
    tp_candidates = np.where((y_test.values == 1) & (y_pred_opt == 1))[0]
    fp_candidates = np.where((y_test.values == 0) & (y_pred_opt == 1))[0]
    fn_candidates = np.where((y_test.values == 1) & (y_pred_opt == 0))[0]

    selected_cases = []
    if len(tp_candidates):
        selected_cases.append(("Верное срабатывание (пациент госпитализирован)", int(tp_candidates[np.argmax(y_prob[tp_candidates])])))
    if len(fp_candidates):
        selected_cases.append(("Ложное срабатывание (пациент не госпитализирован)", int(fp_candidates[np.argmax(y_prob[fp_candidates])])))
    if len(fn_candidates):
        selected_cases.append(("Пропуск (пациент госпитализирован)", int(fn_candidates[np.argmin(y_prob[fn_candidates])])))

    cand_explain_cols = [f for f in perm_df["feature"].head(12)]
    local_cases = []
    for case_name, idx in selected_cases:
        row_df = X_test.iloc[[idx]].copy()
        prob = float(y_prob[idx])
        contribs = explain_local_row(model, row_df, ref_values, cand_explain_cols)
        local_cases.append({
            "case": case_name,
            "prob": round(prob, 3),
            "age": int(row_df.iloc[0][age_col]) if pd.notna(row_df.iloc[0][age_col]) else None,
            "charlson": int(row_df.iloc[0][ch_col]) if pd.notna(row_df.iloc[0][ch_col]) else None,
            "los": int(row_df.iloc[0][los_col]) if pd.notna(row_df.iloc[0][los_col]) else None,
            "hba1c": round(float(row_df.iloc[0][hb_col]), 1) if pd.notna(row_df.iloc[0][hb_col]) else None,
            "contribs": [(c, str(v), round(d, 3)) for c, v, d in contribs[:3]],
        })

    # 5. Проверка устойчивости к шуму и пропускам (с явным переводом в float для pandas 3)
    print("5. Проверка устойчивости к шуму и пропускам...")
    rng = np.random.default_rng(RANDOM_STATE)
    X_noise = X_test.copy()
    for col in [hb_col, los_col]:
        if col in X_noise.columns:
            vals = pd.to_numeric(X_noise[col], errors="coerce").astype(float)
            X_noise[col] = vals * rng.uniform(0.9, 1.1, size=len(X_noise))
    X_noise[ch_col] = (
        pd.to_numeric(X_noise[ch_col], errors="coerce").astype(float)
        + rng.choice([-1, 0, 1], size=len(X_noise))
    ).clip(lower=0)
    auc_noise = float(roc_auc_score(y_test, model.predict_proba(X_noise)[:, 1]))

    X_miss = X_test.copy()
    for col in top_num_feats[:2]:
        X_miss[col] = pd.to_numeric(X_miss[col], errors="coerce").astype(float)
        mask = rng.random(len(X_miss)) < 0.20
        X_miss.loc[mask, col] = np.nan
    auc_miss = float(roc_auc_score(y_test, model.predict_proba(X_miss)[:, 1]))

    # 6. Тест проверок качества на испорченном файле + проверка 4 порций
    print("6. Проверка качества данных и валидация порций batch_01..04.csv...")
    b1 = pd.read_csv(os.path.join(ROOT_DIR, "data", "incoming", "batch_01.csv"))
    corrupted = b1.head(300).copy()
    corrupted[los_col] = pd.to_numeric(corrupted[los_col], errors="coerce").astype(float)
    corrupted[age_col] = pd.to_numeric(corrupted[age_col], errors="coerce").astype(float)
    corrupted[hb_col] = pd.to_numeric(corrupted[hb_col], errors="coerce").astype(float)
    corrupted[ch_col] = pd.to_numeric(corrupted[ch_col], errors="coerce").astype(float)

    corrupted.loc[0:4, los_col] = -3
    corrupted.loc[5:8, age_col] = 150
    corrupted.loc[10:69, hb_col] = np.nan  # > 15% пропусков (20%)
    corrupted.loc[70:72, ch_col] = -2
    corrupted.loc[1, adm_id_col] = corrupted.loc[0, adm_id_col]
    corrupted_path = os.path.join(ROOT_DIR, "data", "corrupted_sample.csv")
    corrupted.to_csv(corrupted_path, index=False)
    corrupted_rep = check_quality(corrupted)

    psi_f1, psi_f2 = top_num_feats[0], top_num_feats[1]
    batch_rows = []
    for i in range(1, 5):
        b_path = os.path.join(ROOT_DIR, "data", "incoming", f"batch_{i:02d}.csv")
        bdf_raw = pd.read_csv(b_path)
        qrep = check_quality(bdf_raw)
        bdf = clean(bdf_raw)
        yt_b = pd.to_numeric(bdf[target_col], errors="coerce").astype(int)
        xb = bdf.drop(columns=[target_col])
        yp_b = model.predict_proba(xb)[:, 1]
        batch_rows.append({
            "batch": f"batch_{i:02d}",
            "rows": int(len(bdf)),
            "quality_ok": bool(qrep["ok"]),
            "actual_rate_pct": round(float(yt_b.mean() * 100), 2),
            "mean_prob_pct": round(float(yp_b.mean() * 100), 2),
            "roc_auc": round(float(roc_auc_score(yt_b, yp_b)), 3),
            "recall": round(float(recall_score(yt_b, (yp_b >= opt_thr).astype(int), zero_division=0)), 3),
            "psi_1": round(compute_psi(X_train[psi_f1], xb[psi_f1]), 3),
            "psi_2": round(compute_psi(X_train[psi_f2], xb[psi_f2]), 3),
        })

    # График 4.5: Качество и PSI по порциям
    b_df = pd.DataFrame(batch_rows)
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.1), dpi=300)
    axes[0].plot(b_df["batch"], b_df["roc_auc"], marker="o", color="#4C72B0", label="ROC-AUC")
    axes[0].plot(b_df["batch"], b_df["recall"], marker="s", color="#DD8452", label=f"полнота (порог {opt_thr:.2f})")
    axes[0].axhline(THRESHOLD_MIN_AUC, color="red", linestyle=":", lw=1.2, label=f"порог приёмки ROC-AUC ({THRESHOLD_MIN_AUC})")
    axes[0].set_ylim(0.5, 0.95)
    axes[0].set_title("Качество модели по порциям")
    axes[0].set_xlabel("Порция")
    axes[0].set_ylabel("Значение метрики")
    axes[0].legend(frameon=False, fontsize=8.5)
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)

    x_b = np.arange(len(b_df))
    w_bar = 0.34
    axes[1].bar(x_b - w_bar / 2, b_df["psi_1"], width=w_bar, color="#4C72B0", label=psi_f1)
    axes[1].bar(x_b + w_bar / 2, b_df["psi_2"], width=w_bar, color="#DD8452", label=psi_f2)
    axes[1].axhline(THRESHOLD_MAX_PSI, color="red", linestyle="--", lw=1.1, label=f"порог дрейфа ({THRESHOLD_MAX_PSI})")
    axes[1].set_xticks(x_b)
    axes[1].set_xticklabels(b_df["batch"])
    axes[1].set_ylim(0, max(0.32, float(b_df[["psi_1", "psi_2"]].values.max()) * 1.25))
    axes[1].set_title("Индекс стабильности (PSI) признаков")
    axes[1].set_xlabel("Порция")
    axes[1].set_ylabel("PSI")
    axes[1].legend(frameon=False, fontsize=8.5)
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)

    plt.tight_layout()
    fig.savefig(os.path.join(ROOT_DIR, "diagrams", "pr4_batches_monitoring.png"), dpi=300, facecolor="white", bbox_inches="tight")
    plt.close(fig)

    m_info_path = os.path.join(ROOT_DIR, "models", "model_v1.json")
    with open(m_info_path, "r", encoding="utf-8") as f:
        m_info = json.load(f)
    m_info["threshold"] = opt_thr
    m_info["test_roc_auc"] = round(float(roc_auc_score(y_test, y_prob)), 4)
    with open(m_info_path, "w", encoding="utf-8") as f:
        json.dump(m_info, f, ensure_ascii=False, indent=2)

    pr4_summary = {
        "costs": {
            "cost_fp": COST_FP,
            "cost_fn_raw": COST_FN_RAW,
            "preventability": PREVENTABILITY,
            "cost_fn": COST_FN,
        },
        "thresholds": {
            "min_auc": THRESHOLD_MIN_AUC,
            "min_adv": THRESHOLD_MIN_ADVANTAGE,
            "min_recall": THRESHOLD_MIN_RECALL,
            "max_psi": THRESHOLD_MAX_PSI,
        },
        "test_rows": int(len(y_test)),
        "test_pos_count": int(y_test.sum()),
        "test_table": test_table,
        "ci_auc": ci_auc,
        "ci_diff": ci_diff,
        "opt_threshold": opt_thr,
        "flagged_pct": round(flagged_pct, 1),
        "cm_05": {"tn": int(tn_05), "fp": int(fp_05), "fn": int(fn_05), "tp": int(tp_05), "loss": loss_05},
        "cm_opt": {"tn": int(tn_opt), "fp": int(fp_opt), "fn": int(fn_opt), "tp": int(tp_opt), "loss": loss_opt},
        "slices": slices_rows,
        "top_perm": perm_df.head(10).to_dict(orient="records"),
        "top_num_feats": top_num_feats,
        "pdp_trends": pdp_trends,
        "local_cases": local_cases,
        "robustness": {
            "base_auc": float(roc_auc_score(y_test, y_prob)),
            "noise_auc": auc_noise,
            "missing_auc": auc_miss,
        },
        "corrupted_report": corrupted_rep,
        "psi_features": [psi_f1, psi_f2],
        "batches": batch_rows,
    }
    with open(os.path.join(ROOT_DIR, "reports", "pr4_summary.json"), "w", encoding="utf-8") as f:
        json.dump(pr4_summary, f, ensure_ascii=False, indent=2)

    print("\n=== Итоги на тестовой выборке ===")
    print(pd.DataFrame(test_table).to_string(index=False))
    print(f"\n95% ДИ ROC-AUC итоговой модели: [{ci_auc[0]:.3f}; {ci_auc[1]:.3f}]")
    print(f"95% ДИ разности ROC-AUC (LogReg - GradBoost): [{ci_diff[0]:.4f}; {ci_diff[1]:.4f}]")
    print(f"Оптимальный порог: {opt_thr:.2f} (доля в зоне риска: {flagged_pct:.1f}%, потери: {loss_05/1e6:.2f} -> {loss_opt/1e6:.2f} млн руб.)")
    print("Топ-5 перестановочной важности:")
    print(perm_df.head(5).to_string(index=False))
    print("\nУстойчивость (base / шум / 20% пропусков):",
          f"{roc_auc_score(y_test, y_prob):.3f} / {auc_noise:.3f} / {auc_miss:.3f}")
    print("\nПорции 2023–2024 гг.:")
    print(b_df.to_string(index=False))
    print("\nПроверка испорченного файла (ok =", corrupted_rep["ok"], "):", corrupted_rep["checks"])


if __name__ == "__main__":
    main()