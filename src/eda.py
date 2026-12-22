import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    hist_path = os.path.join(ROOT_DIR, "data", "processed", "history.csv")
    if not os.path.isfile(hist_path):
        raise FileNotFoundError("Сначала запустите python src/split_batches.py")

    diagrams_dir = os.path.join(ROOT_DIR, "diagrams")
    os.makedirs(diagrams_dir, exist_ok=True)
    history = pd.read_csv(hist_path)

    y = pd.to_numeric(history["readmitted_30d"], errors="coerce").dropna().astype(int)
    hv = history.loc[y.index].copy()
    hv["readmitted_30d"] = y

    ch_vals = pd.to_numeric(hv["charlson_index"], errors="coerce")
    _, p_ch = stats.mannwhitneyu(ch_vals[y == 1].dropna(), ch_vals[y == 0].dropna())
    los_vals = pd.to_numeric(hv["los_days"], errors="coerce")
    _, p_los = stats.mannwhitneyu(los_vals[y == 1].dropna(), los_vals[y == 0].dropna())
    sub_h3 = hv[["diagnosis_category", "readmitted_30d"]].dropna()
    _, p_h3, _, _ = stats.chi2_contingency(pd.crosstab(sub_h3["diagnosis_category"], sub_h3["readmitted_30d"]))

    print(f"История: {len(hv)} записей, реадмиссий: {y.mean()*100:.1f}%")
    print(f"H1 (Чарльсон): p = {p_ch:.2e} | H2 (los_days): p = {p_los:.2e} | H3 (категория): p = {p_h3:.2e}")

    plt.rcParams["font.family"] = "DejaVu Sans"
    # Рисунок 2.1
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=300)
    counts = hv["readmitted_30d"].value_counts().sort_index()
    bars = axes[0].bar(["не госпитализирован (0)", "реадмиссия (1)"], counts.values, color=["#4C72B0", "#DD8452"], width=0.5)
    for b, c in zip(bars, counts.values):
        axes[0].text(b.get_x() + b.get_width() / 2, c + counts.sum() * 0.02, f"{c:,}\n({c/counts.sum()*100:.1f}%)".replace(",", " "), ha="center", va="bottom", fontsize=9)
    axes[0].set_ylim(0, counts.max() * 1.22)
    axes[0].set_title("Распределение целевой переменной")
    axes[0].set_ylabel("Число госпитализаций, шт.")
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)

    grp = hv.groupby("admit_type")["readmitted_30d"].mean().sort_values(ascending=True) * 100
    bars2 = axes[1].barh(grp.index.astype(str), grp.values, color="#4C72B0", height=0.55)
    for b, v in zip(bars2, grp.values):
        axes[1].text(v + grp.max() * 0.025, b.get_y() + b.get_height() / 2, f"{v:.1f}%", ha="left", va="center", fontsize=9)
    axes[1].set_xlim(0, grp.max() * 1.24)
    axes[1].set_title("Доля повторных госпитализаций по типу приёма")
    axes[1].set_xlabel("Доля повторных госпитализаций, %")
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)
    plt.tight_layout(w_pad=2.5)
    fig.savefig(os.path.join(diagrams_dir, "eda_target.png"), dpi=300, facecolor="white", bbox_inches="tight")
    plt.close(fig)

    # Рисунок 2.2
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=300)
    los_0, los_1 = los_vals[y == 0].dropna(), los_vals[y == 1].dropna()
    bins = np.linspace(1, int(min(90, max(los_0.quantile(0.995), los_1.quantile(0.995)))), 24)
    axes[0].hist(los_0, bins=bins, density=True, alpha=0.65, color="#4C72B0", label="не госпитализирован (0)")
    axes[0].hist(los_1, bins=bins, density=True, alpha=0.65, color="#DD8452", label="реадмиссия (1)")
    axes[0].set_title("Длительность госпитализации в разрезе классов")
    axes[0].set_xlabel("Длительность пребывания, дн.")
    axes[0].set_ylabel("Плотность")
    axes[0].legend(frameon=False)
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)

    ch_grp = pd.Categorical(np.where(ch_vals >= 5, "5+", ch_vals.fillna(0).astype(int).astype(str)), categories=["0", "1", "2", "3", "4", "5+"], ordered=True)
    rate_ch = hv.assign(ch_grp=ch_grp).groupby("ch_grp", observed=False)["readmitted_30d"].mean().dropna() * 100
    axes[1].plot(rate_ch.index.astype(str), rate_ch.values, marker="o", lw=2.0, ms=6, color="#DD8452")
    for xv, yv in zip(rate_ch.index.astype(str), rate_ch.values):
        axes[1].annotate(f"{yv:.1f}%", (xv, yv), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.8)
    axes[1].set_ylim(0, rate_ch.max() * 1.25)
    axes[1].set_title("Повторные госпитализации и индекс Чарльсона")
    axes[1].set_xlabel("Индекс коморбидности Чарльсона, баллы")
    axes[1].set_ylabel("Доля повторных госпитализаций, %")
    axes[1].grid(axis="y", linestyle="--", alpha=0.3)
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)
    plt.tight_layout(w_pad=2.5)
    fig.savefig(os.path.join(diagrams_dir, "eda_features_target.png"), dpi=300, facecolor="white", bbox_inches="tight")
    plt.close(fig)

    # Рисунок 2.3
    num_cands = ["age", "los_days", "charlson_index", "n_diagnoses", "hba1c", "creatinine", "haemoglobin", "readmitted_30d"]
    corr = hv[num_cands].apply(pd.to_numeric, errors="coerce").corr()
    lbls = ["возраст", "длительность, дн.", "индекс Чарльсона", "число диагнозов", "HbA1c, %", "креатинин", "гемоглобин", "реадмиссия (30 дн.)"]
    fig, ax = plt.subplots(figsize=(7.8, 6.2), dpi=300)
    im = ax.imshow(corr.values, cmap="coolwarm", vmin=-1, vmax=1)
    fig.colorbar(im, ax=ax, fraction=0.045, pad=0.04)
    ax.set_xticks(np.arange(len(lbls)))
    ax.set_yticks(np.arange(len(lbls)))
    ax.set_xticklabels(lbls, rotation=35, ha="right", fontsize=9)
    ax.set_yticklabels(lbls, fontsize=9)
    for i in range(len(lbls)):
        for j in range(len(lbls)):
            v = corr.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", color="white" if abs(v) > 0.55 else "black", fontsize=8.5)
    ax.set_title("Корреляции числовых признаков", pad=12)
    plt.tight_layout()
    fig.savefig(os.path.join(diagrams_dir, "eda_corr.png"), dpi=300, facecolor="white", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()