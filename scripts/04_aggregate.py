"""
FICHEIRO: 04_aggregate.py
OBJETIVO: Agregar resultados e gerar gráficos para o relatório.
"""

import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.metrics import confusion_matrix, roc_curve, auc
from sklearn.preprocessing import label_binarize

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from config import (
    METRICS_CSV,
    PREDICTIONS_DIR,
    RESULTS_DIR,
    FIGS_MODELS,
    FIGS_ERRORS,
)

CLASS_NAMES = {0: "Low", 1: "Moderate", 2: "High"}
CLASS_LABELS = [0, 1, 2]
PRIMARY_METRICS = ["f1_macro", "roc_auc_ovr", "accuracy"]


def iqr(series: pd.Series) -> float:
    """Intervalo interquartil (Q3 - Q1)."""
    return float(series.quantile(0.75) - series.quantile(0.25))


def load_predictions(pred_dir: Path = PREDICTIONS_DIR) -> list[dict]:
    """Lê todos os ficheiros .npz guardados pelo 03_experiments.py."""
    records = []
    if not pred_dir.exists():
        return records

    for path in sorted(pred_dir.glob("pred_s*.npz")):
        # Espera formato: pred_s000_<scenario>_<model>.npz
        stem = path.stem.removeprefix("pred_")
        parts = stem.split("_")
        if len(parts) < 3:
            continue
        split_str = parts[0].removeprefix("s")
        split_id = int(split_str) if split_str.isdigit() else parts[0]
        model_name = parts[-1]
        scenario = "_".join(parts[1:-1])

        data = np.load(path)
        records.append({
            "split_id": split_id,
            "scenario": scenario,
            "model": model_name,
            "y_true": data["y_true"],
            "y_pred": data["y_pred"],
            "y_score": data["y_score"] if "y_score" in data else np.array([]),
        })
    return records


def summarize_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """Calcula média, mediana, std e IQR por (scenario, model)."""
    metrics_present = [m for m in PRIMARY_METRICS if m in df.columns]
    if not metrics_present:
        metrics_present = df.select_dtypes(include=[np.number]).columns.drop(
            [c for c in ["split_id", "seed", "n_features", "time_s"] if c in df.columns],
            errors="ignore",
        ).tolist()

    agg_funcs = ["mean", "median", "std", iqr]
    summary = df.groupby(["scenario", "model"], as_index=False)[metrics_present].agg(agg_funcs)
    summary.columns = [
        "_".join([c for c in col if c]).strip("_") for col in summary.columns.to_flat_index()
    ]
    return summary


def run_statistical_tests(df: pd.DataFrame, metric: str = "f1_macro") -> dict:
    """
    Aplica Shapiro-Wilk por grupo, comparação global entre modelos (ANOVA / Kruskal)
    e testes emparelhados de Wilcoxon entre pares de modelos dentro de cada cenário.
    """
    if metric not in df.columns:
        return {}

    shapiro_rows = []
    for (scenario, model), grp in df.groupby(["scenario", "model"]):
        vals = grp[metric].dropna().values
        if len(vals) >= 3 and np.ptp(vals) > 0:
            stat_w, p_w = stats.shapiro(vals)
            shapiro_rows.append({
                "scenario": scenario,
                "model": model,
                "n": len(vals),
                "shapiro_W": round(float(stat_w), 4),
                "p_value": round(float(p_w), 4),
                "normal_at_0.05": bool(p_w > 0.05),
            })
    df_shapiro = pd.DataFrame(shapiro_rows)

    global_rows = []
    wilcoxon_rows = []
    for scenario, grp in df.groupby("scenario"):
        piv = grp.pivot(index="split_id", columns="model", values=metric).dropna()
        models_avail = list(piv.columns)
        if len(models_avail) >= 2:
            arrays = [piv[m].values for m in models_avail]
            f_stat, p_anova = stats.f_oneway(*arrays)
            kw_stat, p_kw = stats.kruskal(*arrays)
            global_rows.append({
                "scenario": scenario,
                "n_splits": len(piv),
                "anova_F": round(float(f_stat), 4),
                "anova_p": round(float(p_anova), 4),
                "kruskal_H": round(float(kw_stat), 4),
                "kruskal_p": round(float(p_kw), 4),
            })

            for i in range(len(models_avail)):
                for j in range(i + 1, len(models_avail)):
                    m1, m2 = models_avail[i], models_avail[j]
                    diff = piv[m1].values - piv[m2].values
                    if np.allclose(diff, 0):
                        w_stat, p_wilc = 0.0, 1.0
                    else:
                        w_stat, p_wilc = stats.wilcoxon(piv[m1].values, piv[m2].values)
                    wilcoxon_rows.append({
                        "scenario": scenario,
                        "model_a": m1,
                        "model_b": m2,
                        "median_diff": round(float(np.median(diff)), 4),
                        "wilcoxon_stat": round(float(w_stat), 4),
                        "p_value": round(float(p_wilc), 4),
                    })

    return {
        "shapiro": df_shapiro,
        "global": pd.DataFrame(global_rows),
        "wilcoxon": pd.DataFrame(wilcoxon_rows),
    }


def plot_model_comparisons(df: pd.DataFrame, metric: str = "f1_macro"):
    """Gera boxplots por modelo/cenário e heatmap de performance (Modelo x Cenário)."""
    if metric not in df.columns:
        return

    # 1. Boxplot comparativo
    plt.figure(figsize=(11, 6))
    sns.boxplot(data=df, x="model", y=metric, hue="scenario", palette="Set2")
    plt.title(f"Comparação de {metric} por Modelo e Cenário")
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    plt.savefig(FIGS_MODELS / f"boxplot_{metric}_model_scenario.png", bbox_inches="tight")
    plt.close()

    # 2. Heatmap Modelo x Cenário (média)
    piv_mean = df.pivot_table(index="model", columns="scenario", values=metric, aggfunc="mean")
    plt.figure(figsize=(9, 6))
    sns.heatmap(piv_mean, annot=True, fmt=".4f", cmap="YlGnBu")
    plt.title(f"Heatmap de Performance Média ({metric}) — Modelo vs Cenário")
    plt.tight_layout()
    plt.savefig(FIGS_MODELS / f"heatmap_{metric}_model_scenario.png", bbox_inches="tight")
    plt.close()


def plot_best_model_diagnostics(df_metrics: pd.DataFrame, preds: list[dict], metric: str = "f1_macro"):
    """Gera matriz de confusão e curvas ROC do par (cenário, modelo) com maior média."""
    if df_metrics.empty or not preds or metric not in df_metrics.columns:
        return

    best_row = (
        df_metrics.groupby(["scenario", "model"], as_index=False)[metric]
        .mean()
        .sort_values(metric, ascending=False)
        .iloc[0]
    )
    best_scenario, best_model = best_row["scenario"], best_row["model"]
    matching = [p for p in preds if p["scenario"] == best_scenario and p["model"] == best_model]
    if not matching:
        return

    y_true = np.concatenate([p["y_true"] for p in matching])
    y_pred = np.concatenate([p["y_pred"] for p in matching])

    # Matriz de confusão
    cm = confusion_matrix(y_true, y_pred, labels=CLASS_LABELS)
    labels_txt = [CLASS_NAMES.get(c, str(c)) for c in CLASS_LABELS]
    plt.figure(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels_txt, yticklabels=labels_txt)
    plt.title(f"Matriz de Confusão — {best_model} ({best_scenario})")
    plt.xlabel("Previsto")
    plt.ylabel("Real")
    plt.tight_layout()
    plt.savefig(FIGS_ERRORS / "confusion_matrix_best_model.png", bbox_inches="tight")
    plt.close()

    # Curvas ROC multiclasse (One-vs-Rest), se houver y_score com forma (N, n_classes)
    scores_list = [p["y_score"] for p in matching if p["y_score"].ndim == 2 and p["y_score"].shape[1] == len(CLASS_LABELS)]
    if scores_list:
        y_score = np.vstack(scores_list)
        y_bin = label_binarize(y_true, classes=CLASS_LABELS)

        plt.figure(figsize=(8, 6))
        for idx, cls_id in enumerate(CLASS_LABELS):
            fpr, tpr, _ = roc_curve(y_bin[:, idx], y_score[:, idx])
            roc_auc = auc(fpr, tpr)
            plt.plot(fpr, tpr, label=f"{CLASS_NAMES.get(cls_id, cls_id)} (AUC = {roc_auc:.3f})")

        plt.plot([0, 1], [0, 1], "k--", linewidth=1)
        plt.title(f"Curvas ROC (OvR) — {best_model} ({best_scenario})")
        plt.xlabel("Taxa de Falsos Positivos (FPR)")
        plt.ylabel("Taxa de Verdadeiros Positivos (TPR)")
        plt.legend(loc="lower right")
        plt.tight_layout()
        plt.savefig(FIGS_ERRORS / "roc_curves_best_model.png", bbox_inches="tight")
        plt.close()


def run_aggregate():
    if not METRICS_CSV.exists():
        raise FileNotFoundError(
            f"Ficheiro de métricas não encontrado: {METRICS_CSV}. Corre primeiro: python -m scripts.03_experiments"
        )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGS_MODELS.mkdir(parents=True, exist_ok=True)
    FIGS_ERRORS.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    df_metrics = pd.read_csv(METRICS_CSV)
    preds = load_predictions(PREDICTIONS_DIR)

    # 1. Resumo descritivo
    summary = summarize_metrics(df_metrics)
    summary_path = RESULTS_DIR / "metrics_summary.csv"
    summary.to_csv(summary_path, index=False)
    print(f"Resumo guardado em: {summary_path}")

    # 2. Testes estatísticos
    stats_res = run_statistical_tests(df_metrics, metric="f1_macro")
    for name, tbl in stats_res.items():
        if not tbl.empty:
            out_path = RESULTS_DIR / f"stats_{name}.csv"
            tbl.to_csv(out_path, index=False)
            print(f"Teste '{name}' guardado em: {out_path}")

    # 3. Gráficos comparativos e do melhor modelo
    for m in [c for c in ["f1_macro", "roc_auc_ovr"] if c in df_metrics.columns]:
        plot_model_comparisons(df_metrics, metric=m)

    plot_best_model_diagnostics(df_metrics, preds, metric="f1_macro")
    print(f"Figuras guardadas em: {FIGS_MODELS} e {FIGS_ERRORS}")


if __name__ == "__main__":
    run_aggregate()