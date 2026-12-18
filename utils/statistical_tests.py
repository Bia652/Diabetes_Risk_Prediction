"""
FICHEIRO: statistical_tests.py
OBJETIVO: Avaliar a normalidade das métricas por split e comparar modelos / cenários
          de forma estatística (testes paramétricos e não-paramétricos).

Generative AI Disclosure: Generative AI tools were used to assist with code
refactoring, plotting adjustments, and boilerplate formatting. All statistical
logic, assumptions, and outputs were reviewed and validated by the authors.
"""

from pathlib import Path
import matplotlib.colors as mcolors
from matplotlib.patches import Patch, Rectangle
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
import seaborn as sns


def check_normality(
    df: pd.DataFrame,
    metric: str = "f1_macro",
    group_cols: list[str] = ["scenario", "model"],
    alpha: float = 0.05,
) -> pd.DataFrame:
    """
    Aplica o teste de Shapiro-Wilk a cada grupo (ex: par cenário x modelo)
    para verificar se os valores ao longo dos splits seguem uma distribuição normal.
    """
    if metric not in df.columns:
        raise ValueError(f"Métrica '{metric}' não encontrada no DataFrame.")

    rows = []
    for keys, grp in df.groupby(group_cols):
        if not isinstance(keys, tuple):
            keys = (keys,)
        vals = pd.to_numeric(grp[metric], errors="coerce").dropna().to_numpy(dtype=float)

        row = dict(zip(group_cols, keys))
        row["n"] = int(len(vals))

        # Shapiro-Wilk exige pelo menos 3 amostras e variância não nula
        if len(vals) < 3 or np.ptp(vals) == 0.0:
            row.update({
                "shapiro_W": np.nan,
                "p_value": np.nan,
                "is_normal": False,
                "violates_normality": False,
                "note": "amostras < 3 ou valores constantes",
            })
        else:
            stat_w, p_val = stats.shapiro(vals)
            is_norm = bool(p_val >= alpha)
            row.update({
                "shapiro_W": round(float(stat_w), 4),
                "p_value": float(p_val),
                "is_normal": is_norm,
                "violates_normality": not is_norm,
                "note": "",
            })
        rows.append(row)

    return pd.DataFrame(rows)


def global_model_comparison(
    df: pd.DataFrame,
    metric: str = "f1_macro",
    by_col: str = "scenario",
    subject_col: str = "split_id",
    model_col: str = "model",
) -> pd.DataFrame:
    """
    Compara globalmente vários modelos (dentro de cada grupo, ex: cada cenário)
    usando ANOVA one-way (paramétrico), Kruskal-Wallis (não-paramétrico) e
    Friedman (emparelhado por split_id quando todos os modelos têm todos os splits).
    """
    if metric not in df.columns:
        raise ValueError(f"Métrica '{metric}' não encontrada no DataFrame.")

    rows = []
    for grp_val, grp in df.groupby(by_col):
        piv = grp.pivot_table(index=subject_col, columns=model_col, values=metric, aggfunc="mean")
        models = list(piv.columns)

        if len(models) < 2:
            continue

        indep_arrays = [piv[m].dropna().to_numpy(dtype=float) for m in models]
        valid_indep = [arr for arr in indep_arrays if len(arr) >= 2]

        anova_stat, anova_p = (np.nan, np.nan)
        kw_stat, kw_p = (np.nan, np.nan)
        if len(valid_indep) >= 2:
            anova_stat, anova_p = stats.f_oneway(*valid_indep)
            if all(np.ptp(arr) > 0 for arr in valid_indep):
                kw_stat, kw_p = stats.kruskal(*valid_indep)

        piv_complete = piv.dropna()
        friedman_stat, friedman_p = (np.nan, np.nan)
        if len(piv_complete) >= 2 and len(models) >= 3:
            cols_complete = [piv_complete[m].to_numpy(dtype=float) for m in models]
            if not all(np.allclose(cols_complete[0], c) for c in cols_complete[1:]):
                friedman_stat, friedman_p = stats.friedmanchisquare(*cols_complete)

        rows.append({
            by_col: grp_val,
            "n_models": len(models),
            "n_complete_splits": int(len(piv_complete)),
            "anova_F": round(float(anova_stat), 4) if pd.notna(anova_stat) else np.nan,
            "anova_p": round(float(anova_p), 6) if pd.notna(anova_p) else np.nan,
            "kruskal_H": round(float(kw_stat), 4) if pd.notna(kw_stat) else np.nan,
            "kruskal_p": round(float(kw_p), 6) if pd.notna(kw_p) else np.nan,
            "friedman_Q": round(float(friedman_stat), 4) if pd.notna(friedman_stat) else np.nan,
            "friedman_p": round(float(friedman_p), 6) if pd.notna(friedman_p) else np.nan,
        })

    return pd.DataFrame(rows)


def pairwise_wilcoxon(
    df: pd.DataFrame,
    metric: str = "f1_macro",
    by_col: str = "scenario",
    subject_col: str = "split_id",
    model_col: str = "model",
    adjust_holm: bool = True,
    alpha: float = 0.05,
) -> pd.DataFrame:
    """
    Compara todos os pares de modelos (ou cenários) emparelhados pelo mesmo split_id
    usando o teste de Wilcoxon signed-rank, com correção opcional de Holm-Bonferroni.
    """
    if metric not in df.columns:
        raise ValueError(f"Métrica '{metric}' não encontrada no DataFrame.")

    rows = []
    for grp_val, grp in df.groupby(by_col):
        piv = grp.pivot_table(index=subject_col, columns=model_col, values=metric, aggfunc="mean")
        cols = list(piv.columns)

        grp_rows = []
        for i in range(len(cols)):
            for j in range(i + 1, len(cols)):
                a, b = cols[i], cols[j]
                paired = piv[[a, b]].dropna()
                if len(paired) < 2:
                    continue

                va = paired[a].to_numpy(dtype=float)
                vb = paired[b].to_numpy(dtype=float)
                diff = va - vb

                if np.allclose(diff, 0.0):
                    w_stat, p_val = 0.0, 1.0
                else:
                    w_stat, p_val = stats.wilcoxon(va, vb)

                grp_rows.append({
                    by_col: grp_val,
                    "group_a": a,
                    "group_b": b,
                    "n_pairs": int(len(paired)),
                    "median_a": round(float(np.median(va)), 4),
                    "median_b": round(float(np.median(vb)), 4),
                    "median_diff_a_minus_b": round(float(np.median(diff)), 4),
                    "wilcoxon_W": round(float(w_stat), 4),
                    "p_value": float(p_val),
                })

        if grp_rows and adjust_holm:
            m_tests = len(grp_rows)
            order = np.argsort([r["p_value"] for r in grp_rows])
            running_max = 0.0
            adj_p = np.ones(m_tests, dtype=float)
            for rank, idx in enumerate(order):
                raw_p = grp_rows[idx]["p_value"]
                scaled = min(1.0, raw_p * (m_tests - rank))
                running_max = max(running_max, scaled)
                adj_p[idx] = running_max
            for idx, r in enumerate(grp_rows):
                p_holm = float(adj_p[idx])
                r["p_adj_holm"] = round(p_holm, 6)
                r["p_value"] = round(float(r["p_value"]), 6)
                r["significant_holm"] = bool(p_holm < alpha)
        else:
            for r in grp_rows:
                p_raw = float(r["p_value"])
                r["p_value"] = round(p_raw, 6)
                r["significant_raw"] = bool(p_raw < alpha)

        rows.extend(grp_rows)

    return pd.DataFrame(rows)


def run_all_statistical_tests(
    df: pd.DataFrame,
    metrics: list[str] = ["f1_macro", "roc_auc_ovr", "accuracy"],
    alpha: float = 0.05,
) -> dict[str, pd.DataFrame]:
    """
    Executa normalidade, comparação global e testes emparelhados de Wilcoxon
    para todas as métricas presentes em `df` e devolve um dicionário de DataFrames.
    """
    available_metrics = [m for m in metrics if m in df.columns]
    norm_list, global_list, wilc_list = [], [], []

    for m in available_metrics:
        t_norm = check_normality(df, metric=m, alpha=alpha)
        t_norm.insert(0, "metric", m)
        norm_list.append(t_norm)

        t_glob = global_model_comparison(df, metric=m, by_col="scenario", model_col="model")
        t_glob.insert(0, "metric", m)
        global_list.append(t_glob)

        t_wilc = pairwise_wilcoxon(df, metric=m, by_col="scenario", model_col="model", alpha=alpha)
        t_wilc.insert(0, "metric", m)
        wilc_list.append(t_wilc)

    return {
        "normality": pd.concat(norm_list, ignore_index=True) if norm_list else pd.DataFrame(),
        "global": pd.concat(global_list, ignore_index=True) if global_list else pd.DataFrame(),
        "wilcoxon": pd.concat(wilc_list, ignore_index=True) if wilc_list else pd.DataFrame(),
    }


def _build_wilcoxon_matrix(grp: pd.DataFrame, p_col: str) -> pd.DataFrame:
    models = sorted(set(grp["group_a"]).union(set(grp["group_b"])))
    mat = pd.DataFrame(np.nan, index=models, columns=models, dtype=float)
    np.fill_diagonal(mat.values, 1.0)
    for _, r in grp.iterrows():
        a, b, pv = r["group_a"], r["group_b"], r[p_col]
        mat.loc[a, b] = pv
        mat.loc[b, a] = pv
    return mat


def plot_statistical_results(
    stats_dict: dict[str, pd.DataFrame],
    out_dir,
    metric: str = "f1_macro",
    alpha: float = 0.05,
):
    """
    Gera figuras resumidas para:
    1) p-values do teste de Shapiro-Wilk (destacando violações < alpha e
       reportando grupos constantes/NaN em separado);
    2) matrizes de p-value ajustado (Holm) do Wilcoxon a pares por cenário.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    # 1. Normalidade (Shapiro-Wilk)
    df_norm = stats_dict.get("normality", pd.DataFrame())
    if not df_norm.empty and "metric" in df_norm.columns:
        sub_all = df_norm[df_norm["metric"] == metric]

        if "note" in sub_all.columns:
            const_rows = sub_all[sub_all["note"] != ""]
            if not const_rows.empty:
                print(f"[INFO Shapiro {metric}] Grupos sem teste (constantes/n<3):")
                for _, r in const_rows.iterrows():
                    print(f"  - {r.get('model')} | {r.get('scenario')} ({r.get('note')})")

        violations = sub_all[sub_all["p_value"].notna() & (sub_all["p_value"] < alpha)]
        if not violations.empty:
            print(f"[INFO Shapiro {metric}] Violações efetivas (p < {alpha}):")
            for _, r in violations.iterrows():
                print(f"  - {r.get('model')} | {r.get('scenario')}: p={r['p_value']:.4f}")

        sub_n = sub_all.dropna(subset=["p_value"])
        if not sub_n.empty:
            plt.figure(figsize=(10, 5))
            ax = sns.barplot(data=sub_n, x="model", y="p_value", hue="scenario", palette="Set2")
            ax.axhline(alpha, color="crimson", linestyle="--", linewidth=1.4, label=f"α = {alpha}")
            ax.set_title(
                f"Normalidade das Métricas por Modelo (Shapiro-Wilk) — {metric}\n"
                f"Valores acima da linha (p ≥ {alpha}) sugerem distribuição normal",
                fontsize=12,
                pad=12,
            )
            ax.set_ylabel("Valor-p (p-value)")
            ax.set_xlabel("Modelo")
            ax.tick_params(axis="x", rotation=25)
            plt.setp(ax.get_xticklabels(), ha="right")
            ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left")
            plt.tight_layout()
            plt.savefig(out_dir / f"stats_shapiro_{metric}.png", bbox_inches="tight")
            plt.close()

    # 2. Matrizes de p-value ajustado (Wilcoxon + Holm) por cenário
    df_w = stats_dict.get("wilcoxon", pd.DataFrame())
    if not df_w.empty and "metric" in df_w.columns:
        sub_w = df_w[df_w["metric"] == metric]
        p_col = "p_adj_holm" if "p_adj_holm" in sub_w.columns else "p_value"
        teste_label = "Wilcoxon com correção de Holm" if p_col == "p_adj_holm" else "Wilcoxon (sem correção)"

        # Paleta em tons de azul com melhor contraste e progressão
        azul_cores = [
            "#dceeff",  # azul gelo suave
            "#b8dafa",  # azul claro
            "#90c7f9",  # azul médio vivo
            "#64b2fb",  # azul royal
            "#3fa0fb",  # azul marinho profundo
        ]
        cmap_azul = mcolors.LinearSegmentedColormap.from_list("azul_custom", azul_cores, N=256)

        vmax_scale = 1
        norm = mcolors.Normalize(vmin=0.0, vmax=vmax_scale)
        border_red = "#b70101"  # vermelho vivo

        matrices = {}
        for scenario, grp in sub_w.groupby("scenario"):
            mat = _build_wilcoxon_matrix(grp, p_col)
            matrices[scenario] = mat

            fig, ax = plt.subplots(figsize=(8.2, 6.8))
            sns.heatmap(
                mat,
                ax=ax,
                annot=False,
                cmap=cmap_azul,
                vmin=0.0,
                vmax=vmax_scale,
                linewidths=0.0,
                linecolor="#08284f",
                cbar_kws={"label": f"Valor-p ({p_col})"},
            )

            for row_i, r_idx in enumerate(mat.index):
                for col_i, c_idx in enumerate(mat.columns):
                    v = mat.loc[r_idx, c_idx]
                    if pd.isna(v):
                        continue

                    rgba = cmap_azul(norm(min(v, vmax_scale)))
                    luminance = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
                    text_color = "#061a33" if luminance > 0.52 else "#ffffff"
                    is_nonsig = bool(v >= alpha)

                    if is_nonsig:
                        ax.add_patch(
                            Rectangle(
                                (col_i + 0.01, row_i + 0.01),
                                0.98,
                                0.98,
                                fill=False,
                                edgecolor=border_red,
                                linewidth=0.8,
                                zorder=4,
                            )
                        )

                    ax.text(
                        col_i + 0.5,
                        row_i + 0.5,
                        f"{v:.3f}",
                        ha="center",
                        va="center",
                        color=text_color,
                        fontsize=9.5,
                        zorder=5,
                    )

            legend_handles = [
                Patch(
                    facecolor="none",
                    edgecolor=border_red,
                    linewidth=1.2,
                    label=f"Diferença não significativa ({p_col} ≥ {alpha})",
                )
            ]
            ax.legend(
                handles=legend_handles,
                loc="lower center",
                bbox_to_anchor=(0.5, 1.01),
                frameon=False,
                fontsize=9.5,
            )

            ax.set_title(
                f"Comparação entre Modelos ({teste_label})\n"
                f"Cenário: {scenario} | Métrica: {metric}",
                fontsize=12,
                pad=28,
            )
            fig.tight_layout()
            fig.savefig(out_dir / f"stats_wilcoxon_{metric}_{scenario}.png", bbox_inches="tight")
            plt.close(fig)

        names = list(matrices.keys())
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                m1, m2 = matrices[names[i]], matrices[names[j]]
                if m1.shape == m2.shape and np.allclose(m1.fillna(-1), m2.fillna(-1)):
                    print(f"[AVISO Wilcoxon {metric}] Matrizes idênticas entre '{names[i]}' e '{names[j]}'.")


if __name__ == "__main__":
    import os
    import sys

    sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
    from config import FIGS_MODELS, METRICS_CSV

    df_m = pd.read_csv(METRICS_CSV)
    res = run_all_statistical_tests(df_m, metrics=["f1_macro", "roc_auc_ovr", "accuracy"], alpha=0.05)

    for nome, tabela in res.items():
        print(f"\n=== {nome.upper()} ===")
        print(tabela.to_string(index=False))

    for m in ["f1_macro", "roc_auc_ovr", "accuracy"]:
        if m in df_m.columns:
            plot_statistical_results(stats_dict=res, out_dir=FIGS_MODELS, metric=m, alpha=0.05)