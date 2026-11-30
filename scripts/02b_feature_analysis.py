"""
FICHEIRO: scripts/02b_feature_analysis.py
OBJETIVO: Gerar gráficos de análise de features (Kruskal-Wallis, ROC-AUC, PCA 3D e PCA vs LDA)
          usando apenas o conjunto de treino do split_000 (sem data leakage).
EXECUÇÃO: python -m scripts.02b_feature_analysis
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.preprocessing import StandardScaler

# Fallback caso seja executado diretamente
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from config import DATA_CLEAN, FIGS_FEATURES
from src.splits import load_split
from src.features import _kruskal_score, _univariate_auc_score

CLASS_NAMES = {0: 'Low', 1: 'Moderate', 2: 'High'}

CLASS_ORDER = ['Low', 'Moderate', 'High']


def plot_feature_rankings(X_train: pd.DataFrame, y_train: pd.Series, top_n: int = 15):
    """
    Gera o ranking Top 15 por Kruskal-Wallis (H) e por ROC-AUC univariado,
    com linha de corte no Top 10 para evidenciar o 'cotovelo'.
    """
    feature_names = X_train.columns.tolist()
    kw_scores, _ = _kruskal_score(X_train.values, y_train.values)
    auc_scores, _ = _univariate_auc_score(X_train.values, y_train.values)

    df_kw = pd.DataFrame({'feature': feature_names, 'score': kw_scores}).sort_values('score', ascending=False).head(top_n)
    df_auc = pd.DataFrame({'feature': feature_names, 'score': auc_scores}).sort_values('score', ascending=False).head(top_n)

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # 1. Kruskal-Wallis
    colors_kw = ['#66c2a5' if i < 10 else '#cccccc' for i in range(len(df_kw))]
    axes[0].barh(df_kw['feature'][::-1], df_kw['score'][::-1], color=colors_kw[::-1])
    axes[0].axhline(y=top_n - 10 - 0.5, color='darkred', linestyle='--', linewidth=1.5, label='Corte Top 10')
    axes[0].set_title(f'Top {top_n} Features — Kruskal-Wallis (H)')
    axes[0].set_xlabel('Estatística H')
    axes[0].legend(loc='lower right')

    # 2. ROC-AUC Univariado
    colors_auc = ['#66c2a5' if i < 10 else '#cccccc' for i in range(len(df_auc))]
    axes[1].axvline(x=0.5, color='black', linestyle='-', linewidth=1, label='Aleatório (0.50)', zorder=4)
    axes[1].barh(df_auc['feature'][::-1], df_auc['score'][::-1], color=colors_auc[::-1], zorder=3)
    axes[1].axhline(y=top_n - 10 - 0.5, color='darkred', linestyle='--', linewidth=1.5, label='Corte Top 10', zorder=4)
    axes[1].set_xlim(0.45, 1.0)
    axes[1].set_title(f'Top {top_n} Features — ROC-AUC Univariado (OvR)')
    axes[1].set_xlabel('ROC-AUC Macro')
    axes[1].legend(loc='lower right')

    fig.suptitle('Seleção de Features (Treino split_000): Justificação do Corte no Top 10', fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(FIGS_FEATURES / 'feature_ranking_kw_auc.png', bbox_inches='tight')
    plt.close()


CLASS_PALETTE = {
    'Low': "#4fa78b",       # Set2 Verde
    'Moderate': "#f9743f",  # Set2 Laranja
    'High': "#6482ca",      # Set2 Azul
}


def plot_pca_variance(X_scaled: np.ndarray, threshold: float = 80.0):
    """Scree Plot com barras azuis sólidas e linhas de corte atrás da curva acumulada."""
    pca = PCA().fit(X_scaled)
    var_ind = pca.explained_variance_ratio_ * 100
    var_cum = np.cumsum(var_ind)
    n_comp = int(np.argmax(var_cum >= threshold)) + 1

    fig, ax = plt.subplots(figsize=(10, 5))
    comps = np.arange(1, len(var_ind) + 1)

    # Barras azuis menos claras e sem transparência (alpha=1.0)
    ax.bar(
        comps, var_ind, alpha=1.0, color='#6c84b5',
        label='Variância Individual (%)', zorder=2
    )

    # Linha horizontal de ponta a ponta (zorder=3, atrás da curva acumulada)
    dash_style = (0, (8, 5))
    ax.axhline(
        threshold, color='#e05252', linestyle=dash_style, linewidth=1.4,
        label=f'Limiar {int(threshold)}% ({n_comp} componentes)', zorder=3
    )

    # Curva acumulada SEMPRE à frente (zorder=5)
    ax.plot(
        comps, var_cum, marker='o', markersize=4.5, color='#fc8d62',
        linewidth=2.2, label='Variância Acumulada (%)', zorder=5
    )

    ax.set_title('PCA — Variância Explicada por Componente (Treino split_000)')
    ax.set_xlabel('Componente Principal')
    ax.set_ylabel('Variância Explicada (%)')
    ax.set_ylim(0, 105)
    ax.legend(loc='center right')
    plt.tight_layout()
    plt.savefig(FIGS_FEATURES / 'pca_explained_variance.png', bbox_inches='tight')
    plt.close()


def plot_pca_3d(X_scaled: np.ndarray, y_labels: np.ndarray, sample_size: int = 3000):
    """Projeção PCA 3D com cores mais vivas (alpha=0.85)."""
    pca_3d = PCA(n_components=3, random_state=42)
    X_pca = pca_3d.fit_transform(X_scaled)
    var = pca_3d.explained_variance_ratio_ * 100

    rng = np.random.default_rng(42)
    idx = rng.choice(len(X_pca), size=min(sample_size, len(X_pca)), replace=False)

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')

    for cls in CLASS_ORDER:
        mask = (y_labels[idx] == cls)
        ax.scatter(
            X_pca[idx][mask, 0],
            X_pca[idx][mask, 1],
            X_pca[idx][mask, 2],
            c=CLASS_PALETTE[cls],
            label=cls,
            alpha=0.85,
            s=22,
            edgecolors='#444444',
            linewidth=0.15
        )

    ax.set_xlabel(f'PC1 ({var[0]:.1f}%)')
    ax.set_ylabel(f'PC2 ({var[1]:.1f}%)')
    ax.set_zlabel(f'PC3 ({var[2]:.1f}%)')
    ax.set_title(f'Projeção PCA 3D por Risco de Diabetes (amostra={len(idx)})', fontsize=13, fontweight='bold')
    ax.legend(title='diabetes_risk')
    plt.tight_layout()
    plt.savefig(FIGS_FEATURES / 'pca_3d_projection.png', bbox_inches='tight')
    plt.close()


def plot_pca_vs_lda(X_scaled: np.ndarray, y_train: np.ndarray, y_labels: np.ndarray, sample_size: int = 3000):
    """Compara PCA vs LDA em 2D com cores mais vivas (alpha=0.85) e High por cima."""
    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X_scaled)
    var_pca = pca.explained_variance_ratio_ * 100

    lda = LinearDiscriminantAnalysis(n_components=2)
    X_lda = lda.fit_transform(X_scaled, y_train)
    var_lda = lda.explained_variance_ratio_ * 100

    rng = np.random.default_rng(42)
    idx = rng.choice(len(X_scaled), size=min(sample_size, len(X_scaled)), replace=False)

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    # Desenhar por ordem (Low -> Moderate -> High) com alpha=0.85 para cores vivas
    for z, cls in enumerate(CLASS_ORDER, start=1):
        mask = (y_labels[idx] == cls)
        axes[0].scatter(
            X_pca[idx][mask, 0], X_pca[idx][mask, 1],
            c=CLASS_PALETTE[cls], label=cls, alpha=0.85, s=22,
            edgecolors='white', linewidth=0.25, zorder=z
        )
        axes[1].scatter(
            X_lda[idx][mask, 0], X_lda[idx][mask, 1],
            c=CLASS_PALETTE[cls], label=cls, alpha=0.85, s=22,
            edgecolors='white', linewidth=0.25, zorder=z
        )

    axes[0].set_title('PCA (Não Supervisionado) — PC1 vs PC2')
    axes[0].set_xlabel(f'PC1 ({var_pca[0]:.1f}% variância)')
    axes[0].set_ylabel(f'PC2 ({var_pca[1]:.1f}% variância)')
    axes[0].legend(title='diabetes_risk')

    axes[1].set_title('LDA (Supervisionado) — LD1 vs LD2')
    axes[1].set_xlabel(f'LD1 ({var_lda[0]:.1f}% discriminância)')
    axes[1].set_ylabel(f'LD2 ({var_lda[1]:.1f}% discriminância)')
    axes[1].legend(title='diabetes_risk')

    fig.suptitle(
        'Comparação de Separabilidade das Classes: PCA vs LDA (Treino split_000)',
        fontsize=14, fontweight='bold', y=1.02
    )
    plt.tight_layout()
    plt.savefig(FIGS_FEATURES / 'pca_vs_lda_comparison.png', bbox_inches='tight')
    plt.close()


def run_feature_analysis():
    sns.set_theme(style="whitegrid")
    FIGS_FEATURES.mkdir(parents=True, exist_ok=True)

    print("A carregar dados limpos e split_000 (apenas Treino)...")
    df = pd.read_csv(DATA_CLEAN)
    X_train, y_train, _, _, _, _ = load_split(0, df)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_train)
    y_labels = y_train.map(CLASS_NAMES).values

    print("1/4 A gerar ranking Kruskal-Wallis e ROC-AUC (Top 15 + corte Top 10)...")
    plot_feature_rankings(X_train, y_train, top_n=15)

    print("2/4 A gerar Scree Plot do PCA...")
    plot_pca_variance(X_scaled)

    print("3/4 A gerar projeção PCA 3D...")
    plot_pca_3d(X_scaled, y_labels, sample_size=3000)

    print("4/4 A gerar comparação PCA vs LDA...")
    plot_pca_vs_lda(X_scaled, y_train.values, y_labels, sample_size=3000)

    print(f"\nConcluído! Figuras guardadas em: {FIGS_FEATURES}")


if __name__ == "__main__":
    run_feature_analysis()