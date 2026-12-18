# Nota (IA Generativa): Ferramentas de IA foram usadas como apoio para melhorar e formatar este código. Toda a lógica e resultados foram validados.
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve, auc
from sklearn.preprocessing import label_binarize

# Fallback caso seja executado diretamente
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

AZUL_CORES = ["#fba700","#ffcc66","#addef5","#7bd1f8" ,"#24b3f5"]
CMAP_AZUL = mcolors.LinearSegmentedColormap.from_list("azul_custom", AZUL_CORES, N = 256)


## --- FUNÇÕES AUXILIARES --- ##
def iqr(series: pd.Series) -> float:
    return float(series.quantile(0.75) - series.quantile(0.25))


# Percorre todos os ficheiros .npz em PREDICTIONS_DIR e devolve lista de dicionários com (split_id, scenario, model, y_true, y_pred, y_score)
def load_predictions(pred_dir: Path = PREDICTIONS_DIR) -> list[dict]:
    records = []
    if not pred_dir.exists():
        return records

    for path in sorted(pred_dir.glob("pred_s*.npz")):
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


# Função que sumariza métricas por cenário e modelo, calculando média, mediana, std e IQR
def summarize_metrics(df: pd.DataFrame) -> pd.DataFrame:
    metrics_present = [m for m in PRIMARY_METRICS if m in df.columns]
    if not metrics_present:
        metrics_present = df.select_dtypes(include = [np.number]).columns.drop(
            [c for c in ["split_id", "seed", "n_features", "time_s"] if c in df.columns],
            errors="ignore",
        ).tolist()

    agg_funcs = ["mean", "median", "std", iqr]
    summary = df.groupby(["scenario", "model"], as_index = False)[metrics_present].agg(agg_funcs)
    summary.columns = [
        "_".join([c for c in col if c]).strip("_") for col in summary.columns.to_flat_index()
    ]
    return summary


## --- GRÁFICOS --- ##
def plot_model_comparisons(df: pd.DataFrame, metric: str = "f1_macro"):
    if metric not in df.columns:
        return

    # Boxplot comparativo com linhas tracejadas a separar cada modelo
    plt.figure(figsize=(11, 6))
    ax = sns.boxplot(data = df, x = "model", y = metric, hue = "scenario", palette = "Set2")
    n_models = df["model"].nunique()
    for i in range(n_models - 1):
        ax.axvline(i + 0.5, color = "#64748b", linestyle = "--", linewidth = 0.9, alpha = 0.7, zorder = 0)

    ax.set_title(f"Comparação de {metric} por Modelo e Cenário")
    plt.xticks(rotation = 25, ha = "right")
    plt.tight_layout()
    plt.savefig(FIGS_MODELS / f"boxplot_{metric}_model_scenario.png", bbox_inches = "tight")
    plt.close()

    # Heatmap Modelo x Cenário (média) com a paleta azul de Wilcoxon
    piv_mean = df.pivot_table(index="model", columns="scenario", values = metric, aggfunc = "mean")
    plt.figure(figsize=(9, 6))
    sns.heatmap(
        piv_mean,
        annot = True,
        fmt = ".4f",
        cmap = CMAP_AZUL,
        linewidths = 0.0,
        annot_kws = {"color": "#061a33", "fontsize": 9.5},
    )
    plt.title(f"Heatmap de Performance Média ({metric}) — Modelo vs Cenário")
    plt.tight_layout()
    plt.savefig(FIGS_MODELS / f"heatmap_{metric}_model_scenario.png", bbox_inches = "tight")
    plt.close()

# Gera matriz de confusão e curvas ROC do par (cenário, modelo) com maior média
def plot_best_model_diagnostics(df_metrics: pd.DataFrame, preds: list[dict], metric: str = "f1_macro"):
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
    cm = confusion_matrix(y_true, y_pred, labels = CLASS_LABELS)
    labels_txt = [CLASS_NAMES.get(c, str(c)) for c in CLASS_LABELS]
    plt.figure(figsize = (7, 6))
    sns.heatmap(cm, annot = True, fmt = "d", cmap = "Blues", xticklabels = labels_txt, yticklabels = labels_txt)
    plt.title(f"Matriz de Confusão — {best_model} ({best_scenario})")
    plt.xlabel("Previsto")
    plt.ylabel("Real")
    plt.tight_layout()
    plt.savefig(FIGS_ERRORS / "confusion_matrix_best_model.png", bbox_inches = "tight")
    plt.close()

    # Curvas ROC multiclasse (One-vs-Rest), se houver y_score com forma (N, n_classes)
    scores_list = [p["y_score"] for p in matching if p["y_score"].ndim == 2 and p["y_score"].shape[1] == len(CLASS_LABELS)]
    if scores_list:
        y_score = np.vstack(scores_list)
        y_bin = label_binarize(y_true, classes=CLASS_LABELS)

        plt.figure(figsize = (8, 6))
        for idx, cls_id in enumerate(CLASS_LABELS):
            fpr, tpr, _ = roc_curve(y_bin[:, idx], y_score[:, idx])
            roc_auc = auc(fpr, tpr)
            plt.plot(fpr, tpr, label=f"{CLASS_NAMES.get(cls_id, cls_id)} (AUC = {roc_auc:.3f})")

        plt.plot([0, 1], [0, 1], "k--", linewidth = 1)
        plt.title(f"Curvas ROC (OvR) — {best_model} ({best_scenario})")
        plt.xlabel("Taxa de Falsos Positivos (FPR)")
        plt.ylabel("Taxa de Verdadeiros Positivos (TPR)")
        plt.legend(loc = "lower right")
        plt.tight_layout()
        plt.savefig(FIGS_ERRORS / "roc_curves_best_model.png", bbox_inches = "tight")
        plt.close()


# Função que gera a projeção LDA 2D dos dados de teste, destacando os pontos mal classificados
def plot_lda_misclassified(df_clean: pd.DataFrame, scenario: str = "lda", model: str = "adaboost", split_id: int = 0):
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.preprocessing import StandardScaler
    from utils.splits import load_split

    X_train, y_train, X_val, y_val, X_test, y_test = load_split(split_id, df_clean)

    pred_path = PREDICTIONS_DIR / f"pred_s{split_id:03d}_{scenario}_{model}.npz"
    if not pred_path.exists():
        print(f"Previsões não encontradas: {pred_path}")
        return
    data = np.load(pred_path)
    y_pred = data["y_pred"]
    y_true = data["y_true"]

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    lda = LinearDiscriminantAnalysis(n_components = 2)
    lda.fit(X_train_scaled, y_train.values)
    X_lda = lda.transform(X_test_scaled)

    correct = (y_true == y_pred)
    incorrect = ~correct

    plt.figure(figsize = (8, 6))
    colors = {0: "#4fa78b", 1: "#f9743f", 2: "#6482ca"}

    # Pontos corretos: mais pequenos
    for cls_id in [0, 1, 2]:
        mask = (y_true == cls_id) & correct
        plt.scatter(
            X_lda[mask, 0], X_lda[mask, 1],
            c = colors[cls_id], label = f"{CLASS_NAMES[cls_id]} (correto)",
            alpha = 0.50, s = 12, edgecolors = "none", zorder = 1
        )

    # Pontos mal classificados: ainda mais pequenos
    for cls_id in [0, 1, 2]:
        mask = (y_true == cls_id) & incorrect
        if np.any(mask):
            plt.scatter(
                X_lda[mask, 0], X_lda[mask, 1],
                c = "black", marker = "o",
                s = 10,
                edgecolors = colors[cls_id], linewidths = 0.9,
                label = f"{CLASS_NAMES[cls_id]} (mal classificado)",
                alpha = 0.95, zorder = 5
            )

    plt.title(f"Projeção LDA 2D — {model} ({scenario}), split {split_id}")
    plt.xlabel("LD1")
    plt.ylabel("LD2")
    plt.legend(loc = "best", fontsize = 8)
    plt.tight_layout()
    plt.savefig(FIGS_ERRORS / "lda_misclassified.png", bbox_inches = "tight")
    plt.close()


## --- FUNÇÃO PRINCIPAL --- ##
def run_aggregate():
    if not METRICS_CSV.exists():
        raise FileNotFoundError(
            f"Ficheiro de métricas não encontrado: {METRICS_CSV}. Corre primeiro: python -m scripts.03_experiments"
        )

    RESULTS_DIR.mkdir(parents = True, exist_ok = True)
    FIGS_MODELS.mkdir(parents = True, exist_ok = True)
    FIGS_ERRORS.mkdir(parents = True, exist_ok = True)
    sns.set_theme(style = "whitegrid")

    df_metrics = pd.read_csv(METRICS_CSV)
    preds = load_predictions(PREDICTIONS_DIR)

    # Resumo descritivo
    summary = summarize_metrics(df_metrics)
    summary_path = RESULTS_DIR / "metrics_summary.csv"
    summary.to_csv(summary_path, index = False)
    print(f"Resumo guardado em: {summary_path}")

    # Gráficos comparativos e do melhor modelo
    for m in [c for c in ["f1_macro", "roc_auc_ovr"] if c in df_metrics.columns]:
        plot_model_comparisons(df_metrics, metric = m)

    plot_best_model_diagnostics(df_metrics, preds, metric = "f1_macro")
    print(f"Figuras guardadas em: {FIGS_MODELS} e {FIGS_ERRORS}")

    from config import DATA_CLEAN
    df_clean = pd.read_csv(DATA_CLEAN)
    plot_lda_misclassified(df_clean, scenario = "lda", model = "adaboost", split_id = 0)

if __name__ == "__main__":
    run_aggregate()