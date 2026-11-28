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

import matplotlib.pyplot as plt
import seaborn as sns
import sys
import os

# Adicionar o diretório raiz ao path para importar a pasta src
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.data import load_raw, clean_data, save_clean
from src.config import FIGS_EDA, TARGET_COL

def run_eda():
    sns.set_theme(style="whitegrid")
    
    # 1. Carregar e limpar
    print("A carregar dados...")
    df = load_raw()
    print(f"Shape original: {df.shape}")
    
    # 2. Gráfico de distribuição do Target
    plt.figure(figsize=(6, 4))
    sns.countplot(data=df, x=TARGET_COL, palette='Set2')
    plt.title('Distribuição das Classes de Risco')
    plt.savefig(FIGS_EDA / 'target_distribution.png', bbox_inches='tight')
    plt.close()

    # 3. Heatmap de Correlação
    print("A gerar Heatmap...")
    numeric_cols = df.select_dtypes(include=['float64', 'int64']).columns.tolist()
    plt.figure(figsize=(10, 8))
    corr_matrix = df[numeric_cols].corr()
    sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt='.2f', vmin=-1, vmax=1, linewidths=0.5)
    plt.title('Mapa de Correlação entre Variáveis Numéricas')
    plt.savefig(FIGS_EDA / 'correlation_heatmap.png', bbox_inches='tight')
    plt.close()

    # 4. Boxplots de todas as features
    print("A gerar Boxplots...")
    cols_to_plot = [c for c in numeric_cols if c != TARGET_COL]
    fig, axes = plt.subplots(nrows=3, ncols=3, figsize=(15, 12))
    axes = axes.flatten()
    
    for i, col in enumerate(cols_to_plot):
        sns.boxplot(x=TARGET_COL, y=col, data=df, ax=axes[i], palette='Set2')
        axes[i].set_title(f'Boxplot: {col}')
        axes[i].set_xlabel('')
        
    for j in range(len(cols_to_plot), len(axes)):
        fig.delaxes(axes[j])
        
    plt.tight_layout()
    plt.savefig(FIGS_EDA / 'boxplots_features.png', bbox_inches='tight')
    plt.close()

    # 5. Limpar e guardar
    print("A limpar e guardar dados...")
    df_clean = clean_data(df)
    save_clean(df_clean)
    print("EDA concluída! Figuras guardadas em figs/eda/")

if __name__ == "__main__":
    run_eda()