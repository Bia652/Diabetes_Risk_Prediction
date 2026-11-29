"""
FICHEIRO: 01_eda.py
OBJETIVO: Análise Exploratória de Dados e Limpeza.

O QUE DEVE FAZER (Executar de cima a baixo):
1. Carregar os dados brutos usando src.data.load_raw().
2. Imprimir informações básicas (shape, tipos, nulos, contagem do target).
3. Limpar os dados usando src.data.clean_data() e guardar com save_clean().
4. Gerar e guardar figuras em FIGS_EDA:
   - Countplot do target (ver balanceamento).
   - Histogramas de features numéricas.
   - Heatmap de correlação (Pearson/Spearman).
"""

import math
import os
import sys
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

# Fallback caso seja executado diretamente (python scripts/01_eda.py)
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from config import DATA_CLEAN, DATA_CLEAN_ALL, FIGS_EDA, TARGET_COL
from src.data import (
    load_raw,
    analyze_data,
    plot_city_distribution,
    clean_data,
    save_clean,
)

TARGET_ORDER = ['Low', 'Moderate', 'High']
TARGET_PALETTE = {'Low': '#e41a1c', 'Moderate': '#4daf4a', 'High': '#377eb8'}


def split_list(items: list, n_parts: int) -> list[list]:
    """Divide uma lista em n_parts blocos de tamanho equilibrado."""
    chunk_size = math.ceil(len(items) / n_parts)
    return [items[i:i + chunk_size] for i in range(0, len(items), chunk_size)]


def plot_numeric_all_in_one(df: pd.DataFrame, numeric_cols: list[str]):
    """Gera TODOS os histogramas numa figura e TODOS os boxplots noutra figura."""
    n_cols = 3
    n_rows = math.ceil(len(numeric_cols) / n_cols)

    # 1. Todos os Histogramas no mesmo gráfico
    # Cores suaves (paleta Set2 original) com ordem: Verde (fundo) -> Laranja (meio) -> Azul (frente)
    hist_layers = [
        ('Low',      "#75daba", 0.25, 1),  # Verde suave no fundo
        ('Moderate', "#fc9e79", 0.40, 2),  # Laranja/Salmão suave no meio
        ('High',     "#9eb0db", 0.55, 3),  # Azul suave sempre à frente
    ]

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, 4 * n_rows))
    axes = axes.flatten()

    for i, col in enumerate(numeric_cols):
        col_min, col_max = df[col].min(), df[col].max()
        n_unique = df[col].nunique()

        # Ajustar bins para evitar espaços vazios em variáveis discretas/arredondadas
        if n_unique <= 15:
            hist_kwargs = {'discrete': True}
        elif col in ['hours_sleep_per_night', 'blood_pressure_systolic', 'blood_pressure_diastolic']:
            hist_kwargs = {'bins': 15, 'binrange': (col_min, col_max)}
        else:
            hist_kwargs = {'bins': 30, 'binrange': (col_min, col_max)}

        for label, color, alpha, z in hist_layers:
            subset = df[df[TARGET_COL] == label]
            sns.histplot(
                data=subset,
                x=col,
                kde=True,
                color=color,
                alpha=alpha,
                element='step',
                linewidth=1.5,
                label=label,
                ax=axes[i],
                zorder=z,
                line_kws={'linewidth': 2.0, 'zorder': z + 3},
                **hist_kwargs
            )

        axes[i].set_title(f'Histograma: {col}')
        axes[i].legend(title=TARGET_COL)

    for j in range(len(numeric_cols), len(axes)):
        fig.delaxes(axes[j])

    plt.tight_layout()
    plt.savefig(FIGS_EDA / 'histograms_numeric.png', bbox_inches='tight')
    plt.close()

    # 2. Todos os Boxplots no mesmo gráfico
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, 4 * n_rows))
    axes = axes.flatten()
    for i, col in enumerate(numeric_cols):
        sns.boxplot(
            x=TARGET_COL, y=col, data=df, order=TARGET_ORDER,
            ax=axes[i], palette='Set2'
        )
        axes[i].set_title(f'Boxplot: {col}')
        axes[i].set_xlabel('')
    for j in range(len(numeric_cols), len(axes)):
        fig.delaxes(axes[j])
    plt.tight_layout()
    plt.savefig(FIGS_EDA / 'boxplots_numeric.png', bbox_inches='tight')
    plt.close()


def plot_pairplot_numeric(df: pd.DataFrame, numeric_cols: list[str], sample_size: int = 3000):
    """Gera o pairplot triangular (corner=True) das variáveis numéricas segundo o target."""
    df_plot = df[numeric_cols + [TARGET_COL]]
    if len(df_plot) > sample_size:
        df_plot = df_plot.sample(n=sample_size, random_state=42)

    g = sns.pairplot(
        df_plot,
        hue=TARGET_COL,
        hue_order=TARGET_ORDER,
        palette=TARGET_PALETTE,
        corner=True,
        diag_kind='kde',
        plot_kws={'alpha': 0.55, 's': 18, 'edgecolor': 'white', 'linewidth': 0.3},
        diag_kws={'fill': True, 'alpha': 0.35}
    )
    g.fig.suptitle(f'Pairplot das Variáveis Numéricas por {TARGET_COL} (amostra={len(df_plot)})', y=1.01)
    g.savefig(FIGS_EDA / 'pairplot_numeric.png', bbox_inches='tight')
    plt.close('all')

def plot_best_separating_pairs(df: pd.DataFrame, sample_size: int = 3000):
    """
    Gera subplots ampliados com os pares de variáveis que melhor separam o target,
    focados em fasting_blood_sugar e hba1c_level.
    """
    df_plot = df.sample(n=min(sample_size, len(df)), random_state=42)

    pairs = [
        ('fasting_blood_sugar', 'hba1c_level'),
        ('fasting_blood_sugar', 'bmi'),
        ('hba1c_level', 'bmi'),
        ('fasting_blood_sugar', 'waist_circumference_cm'),
        ('hba1c_level', 'waist_circumference_cm'),
        ('fasting_blood_sugar', 'age'),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    axes = axes.flatten()

    for i, (x_col, y_col) in enumerate(pairs):
        sns.scatterplot(
            data=df_plot,
            x=x_col,
            y=y_col,
            hue=TARGET_COL,
            hue_order=TARGET_ORDER,
            palette=TARGET_PALETTE,
            alpha=0.55,
            s=22,
            edgecolor='white',
            linewidth=0.3,
            ax=axes[i],
            legend=(i == 0)
        )
        axes[i].set_title(f'{x_col} vs {y_col}')

    handles, labels = axes[0].get_legend_handles_labels()
    axes[0].get_legend().remove()
    fig.legend(
        handles, labels,
        title=TARGET_COL,
        loc='upper right',
        bbox_to_anchor=(0.99, 0.98),
        frameon=True
    )

    fig.suptitle(
        'Pares de Variáveis com Maior Poder Discriminativo do Risco de Diabetes',
        fontsize=15,
        fontweight='bold',
        y=1.01
    )
    plt.tight_layout()
    plt.savefig(FIGS_EDA / 'best_separating_pairs.png', bbox_inches='tight')
    plt.close()

def plot_clean_correlations_chunked(df_clean_all: pd.DataFrame, n_parts: int = 4):
    """
    Divide todas as colunas de clean_all.csv em n_parts heatmaps (1/4 cada)
    e gera o gráfico de correlação com o target com rótulos para > 0.2 ou < -0.1.
    """
    feature_cols = [c for c in df_clean_all.columns if c != TARGET_COL]
    chunks = split_list(feature_cols, n_parts)

    for idx, cols in enumerate(chunks, 1):
        sub_cols = cols + [TARGET_COL]
        corr = df_clean_all[sub_cols].corr()

        plt.figure(figsize=(11, 9))
        sns.heatmap(
            corr, annot=True, cmap='coolwarm', fmt='.2f',
            vmin=-1, vmax=1, linewidths=0.5, annot_kws={'size': 8}
        )
        plt.title(f'Correlação (clean_all) — Parte {idx}/{len(chunks)}')
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        plt.savefig(FIGS_EDA / f'correlation_clean_all_part_{idx}.png', bbox_inches='tight')
        plt.close()

    target_corr = (
        df_clean_all.corr()[TARGET_COL]
        .drop(TARGET_COL)
        .sort_values()
    )
    plt.figure(figsize=(11, max(6, len(target_corr) * 0.28)))
    colors = ['salmon' if v < 0 else 'teal' for v in target_corr.values]
    bars = plt.barh(target_corr.index, target_corr.values, color=colors)
    plt.axvline(0, color='black', linewidth=0.8)

    # Colocar o valor numérico à frente das barras com corr > 0.2 ou corr < -0.1
    for bar, val in zip(bars, target_corr.values):
        if val > 0.2 or val < -0.1:
            x_pos = val + 0.01 if val >= 0 else val - 0.01
            ha = 'left' if val >= 0 else 'right'
            plt.text(
                x_pos, bar.get_y() + bar.get_height() / 2,
                f'{val:.2f}', va='center', ha=ha, fontsize=8, fontweight='bold'
            )

    plt.xlim(target_corr.min() - 0.12, target_corr.max() + 0.12)
    plt.title(f'Correlação de Todas as Features com {TARGET_COL} (clean_all)')
    plt.xlabel('Correlação de Pearson')
    plt.tight_layout()
    plt.savefig(FIGS_EDA / 'correlation_with_target_all.png', bbox_inches='tight')
    plt.close()


def run_eda():
    sns.set_theme(style="whitegrid")
    FIGS_EDA.mkdir(parents=True, exist_ok=True)

    # 1. Carregar e analisar dados brutos
    print("A carregar dados brutos...")
    df_raw = load_raw()
    analyze_data(df_raw)

    # 2. Distribuição do Target
    plt.figure(figsize=(6, 4))
    sns.countplot(data=df_raw, x=TARGET_COL, order=TARGET_ORDER, palette='Set2')
    plt.title('Distribuição das Classes de Risco')
    plt.savefig(FIGS_EDA / 'target_distribution.png', bbox_inches='tight')
    plt.close()

    # 3. Distribuição das Cidades (corte 90%)
    if 'city' in df_raw.columns:
        print("A gerar gráfico de distribuição das cidades...")
        plot_city_distribution(df_raw, FIGS_EDA / 'city_distribution_cleaning.png', threshold=0.90)

    # 4. Heatmap das variáveis numéricas originais
    print("A gerar Heatmap numérico...")
    numeric_cols = df_raw.select_dtypes(include=['number']).columns.tolist()
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        df_raw[numeric_cols].corr(), annot=True, cmap='coolwarm',
        fmt='.2f', vmin=-1, vmax=1, linewidths=0.5
    )
    plt.title('Mapa de Correlação entre Variáveis Numéricas Originais')
    plt.tight_layout()
    plt.savefig(FIGS_EDA / 'correlation_heatmap_numeric.png', bbox_inches='tight')
    plt.close()

    # 5. Todos os Histogramas e todos os Boxplots numéricos
    print("A gerar Histogramas e Boxplots numéricos...")
    plot_numeric_all_in_one(df_raw, numeric_cols)

    # 6. Pairplot das variáveis numéricas
    print("A gerar Pairplot numérico...")
    plot_pairplot_numeric(df_raw, numeric_cols, sample_size=3000)

    # 6b. Subplots ampliados dos melhores pares (fasting_blood_sugar e hba1c_level)
    print("A gerar gráfico dos melhores pares discriminativos...")
    plot_best_separating_pairs(df_raw, sample_size=3000)

    # 7. Limpar e guardar clean.csv (top 90% cidades) e clean_all.csv (todas as cidades)
    print("\nA limpar e guardar datasets...")
    df_clean = clean_data(df_raw, city_threshold=0.90)
    save_clean(df_clean, path=DATA_CLEAN)

    df_clean_all = clean_data(df_raw, city_threshold=None)
    save_clean(df_clean_all, path=DATA_CLEAN_ALL)

    # 8. Heatmaps de TODAS as colunas (clean_all) em 4 partes + resumo com target
    print("\nA gerar Heatmaps divididos (1/4 das colunas por gráfico)...")
    plot_clean_correlations_chunked(df_clean_all, n_parts=4)

    print(f"\nEDA concluída! Figuras guardadas em: {FIGS_EDA}")


if __name__ == "__main__":
    run_eda()