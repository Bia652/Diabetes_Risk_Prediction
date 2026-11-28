"""
FICHEIRO: data.py
OBJETIVO: Carregar, limpar e guardar os dados.

FUNÇÕES A IMPLEMENTAR:
1. load_raw() -> pd.DataFrame:
   - Lê o ficheiro original (DATA_RAW) e devolve um DataFrame.

2. clean_data(df) -> pd.DataFrame:
   - Trata valores nulos (ex: preencher com mediana).
   - Converte features categóricas (texto) para numéricas usando pd.get_dummies ou map.
   - Converte a coluna target (TARGET_COL) para valores numéricos (0, 1, 2).
   - Devolve o DataFrame limpo.

3. save_clean(df):
   - Guarda o DataFrame limpo em DATA_CLEAN.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from config import DATA_RAW, DATA_CLEAN, TARGET_COL, FIGS_EDA

def load_raw():
    df = pd.read_csv(DATA_RAW)
    if 'patient_id' in df.columns:
        df = df.drop(columns=['patient_id'])
    df = df.replace(r'^\s*$', np.nan, regex=True)
    return df

def analyze_data(df):
    """Imprime um relatório do estado dos dados antes da limpeza."""
    print("--- ANÁLISE DOS DADOS BRUTOS ---")
    print(f"Shape: {df.shape}")
    
    print("\n1. Valores em falta por coluna:")
    nulos = df.isnull().sum()
    print(nulos[nulos > 0])
    
    print("\n2. Distribuição do Target:")
    print(df[TARGET_COL].value_counts(dropna=False))
    
    print("\n3. Cardinalidade das variáveis categóricas:")
    cat_cols = df.select_dtypes(exclude=['number']).columns
    for col in cat_cols:
        if col != TARGET_COL:
            print(f"{col}: {df[col].nunique()} categorias únicas")

    print("\n4. Detalhes e Opções de cada Feature:")
    for col in df.columns:
        if col == TARGET_COL:
            continue
            
        # Verifica de forma infalível se a coluna é numérica
        if pd.api.types.is_numeric_dtype(df[col]):
            minimo = df[col].min()
            maximo = df[col].max()
            media = df[col].mean()
            print(f"[{col}] Numérica. Min: {minimo:.2f} | Max: {maximo:.2f} | Média: {media:.2f}")
        else:
            # É texto/categórica
            vals = df[col].dropna().unique()
            if len(vals) > 10:
                print(f"[{col}] Categórica ({len(vals)} opções). Exemplos: {list(vals[:5])}...")
            else:
                print(f"[{col}] Categórica ({len(vals)} opções): {list(vals)}")
            
    print("-" * 30 + "\n")


def clean_data(df):
    """Limpa os dados: trata nulos, agrupa cidades e faz encoding."""
    df = df.copy()
    
    # 1. Agrupar cidades com menos de 20 casos em 'Other'
    if 'city' in df.columns:
        city_counts = df['city'].value_counts()
        cidades_frequentes = city_counts[city_counts >= 20].index
        df['city'] = df['city'].apply(lambda x: x if x in cidades_frequentes else 'Other')
        
    # 2. Tratar valores em falta
    cat_cols = df.select_dtypes(include=['object']).columns
    cat_cols = [c for c in cat_cols if c != TARGET_COL]
    for col in cat_cols:
        df[col] = df[col].fillna('Unknown')
        
    num_cols = df.select_dtypes(include=['float64', 'int64']).columns
    for col in num_cols:
        df[col] = df[col].fillna(df[col].median())

    # 3. Converter o Target (Low, Moderate, High) para 0, 1, 2
    target_map = {'Low': 0, 'Moderate': 1, 'High': 2}
    df[TARGET_COL] = df[TARGET_COL].map(target_map)
    
    # 4. Encoding das variáveis categóricas
    df = pd.get_dummies(df, columns=cat_cols, drop_first=True, dtype=int)
    return df

def save_clean(df):
    df.to_csv(DATA_CLEAN, index=False)
    print(f"Dados limpos guardados em: {DATA_CLEAN}")
    print(f"Novo Shape: {df.shape}")

# ==========================================
# BLOCO DE EXECUÇÃO DIRETA (Limpeza)
# ==========================================
if __name__ == "__main__":
    sns.set_theme(style="whitegrid")
    
    df_raw = load_raw()
    analyze_data(df_raw)
    
    # --- Gráfico para justificar a limpeza das cidades ---
    print("A gerar gráfico de distribuição de cidades...")
    plt.figure(figsize=(12, 5))
    df_raw['city'].value_counts().plot(kind='bar', color='teal')
    plt.title('Distribuição Original de Cidades (Justificação do agrupamento em Other)')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(FIGS_EDA / 'city_distribution_cleaning.png', bbox_inches='tight')
    plt.close()
    
    # --- Execução da limpeza ---
    print("\nA limpar e transformar dados...")
    df_clean = clean_data(df_raw)
    save_clean(df_clean)