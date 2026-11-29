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

'''
--- ANÁLISE DOS DADOS BRUTOS ---
Shape: (15000, 18)

1. Valores em falta por coluna (NaN, -1 e strings de missing):
                  coluna    tipo  NaN  -1  str_missing  total_falta  %_falta
     alcohol_consumption     str 3788   0            0         3788    25.25
          smoking_status     str  472   0            0          472     3.15
          income_bracket     str  463   0            0          463     3.09
                     age   int64    0   0            0            0     0.00
                  gender     str    0   0            0            0     0.00
                    city     str    0   0            0            0     0.00
 physical_activity_level     str    0   0            0            0     0.00
 family_history_diabetes     str    0   0            0            0     0.00
               diet_type     str    0   0            0            0     0.00
                     bmi float64    0   0            0            0     0.00
   hours_sleep_per_night float64    0   0            0            0     0.00
            stress_level   int64    0   0            0            0     0.00
             hba1c_level float64    0   0            0            0     0.00
     fasting_blood_sugar   int64    0   0            0            0     0.00
 blood_pressure_systolic   int64    0   0            0            0     0.00
blood_pressure_diastolic   int64    0   0            0            0     0.00
  waist_circumference_cm float64    0   0            0            0     0.00
           diabetes_risk     str    0   0            0            0     0.00
Total geral de células em falta: 4723

2. Distribuição do Target:
diabetes_risk
Low         9000
Moderate    3750
High        2250
Name: count, dtype: int64

3. Cardinalidade das variáveis categóricas:
  gender: 3 categorias únicas
  city: 18 categorias únicas
  family_history_diabetes: 2 categorias únicas
  physical_activity_level: 3 categorias únicas
  diet_type: 4 categorias únicas
  smoking_status: 3 categorias únicas
  alcohol_consumption: 3 categorias únicas
  income_bracket: 3 categorias únicas

4. Detalhes e Opções de cada Feature:
  [age] Numérica | Min: 18.00 | Max: 80.00 | Média: 44.33
  [gender] Categórica (3 opções): ['Female', 'Male', 'Other']
  [city] Categórica (18 opções): ['Mumbai', 'Thane', 'Bengaluru', 'Hyderabad', 'Delhi']...
  [bmi] Numérica | Min: 15.00 | Max: 40.80 | Média: 23.06
  [family_history_diabetes] Categórica (2 opções): ['Yes', 'No']
  [physical_activity_level] Categórica (3 opções): ['Sedentary', 'Moderate', 'Active']
  [diet_type] Categórica (4 opções): ['Vegetarian', 'Non-Vegetarian', 'Pescatarian', 'Vegan']
  [smoking_status] Categórica (3 opções): ['Never', 'Current', 'Former']
  [alcohol_consumption] Categórica (3 opções): ['Never', 'Regular', 'Occasional']
  [hours_sleep_per_night] Numérica | Min: 3.00 | Max: 12.00 | Média: 7.31
  [stress_level] Numérica | Min: 1.00 | Max: 10.00 | Média: 5.94
  [fasting_blood_sugar] Numérica | Min: 72.00 | Max: 400.00 | Média: 168.79
  [hba1c_level] Numérica | Min: 4.80 | Max: 13.40 | Média: 6.88
  [blood_pressure_systolic] Numérica | Min: 80.00 | Max: 200.00 | Média: 139.50
  [blood_pressure_diastolic] Numérica | Min: 50.00 | Max: 120.00 | Média: 86.26
  [waist_circumference_cm] Numérica | Min: 73.20 | Max: 148.20 | Média: 100.21
  [income_bracket] Categórica (3 opções): ['High', 'Low', 'Middle']
-----------------------------------
'''

"""
FICHEIRO: src/data.py
OBJETIVO: Carregar, analisar, limpar e guardar os dados.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from config import DATA_RAW, DATA_CLEAN, TARGET_COL


def load_raw() -> pd.DataFrame:
    """Lê o ficheiro original, remove patient_id e converte espaços vazios em NaN."""
    df = pd.read_csv(DATA_RAW)
    if 'patient_id' in df.columns:
        df = df.drop(columns=['patient_id'])
    df = df.replace(r'^\s*$', np.nan, regex=True)
    return df


def analyze_data(df: pd.DataFrame) -> pd.DataFrame:
    """Imprime um relatório completo do estado dos dados antes da limpeza."""
    print("--- ANÁLISE DOS DADOS BRUTOS ---")
    print(f"Shape: {df.shape}")

    # 1. Auditoria completa de valores em falta (NaN, -1, strings suspeitas)
    missing_strings = {'', 'missing', 'unknown', 'na', 'n/a', 'none', '?', 'null'}
    rows = []
    for col in df.columns:
        n_nan = int(df[col].isna().sum())
        if pd.api.types.is_numeric_dtype(df[col]):
            n_minus1 = int((df[col] == -1).sum())
            n_str_missing = 0
        else:
            s_clean = df[col].dropna().astype(str).str.strip().str.lower()
            n_minus1 = int((s_clean == '-1').sum())
            n_str_missing = int(s_clean.isin(missing_strings).sum())

        total_falta = n_nan + n_minus1 + n_str_missing
        rows.append({
            'coluna': col,
            'tipo': str(df[col].dtype),
            'NaN': n_nan,
            '-1': n_minus1,
            'str_missing': n_str_missing,
            'total_falta': total_falta,
            '%_falta': round((total_falta / len(df)) * 100, 2)
        })

    missing_report = pd.DataFrame(rows).sort_values(by='total_falta', ascending=False)
    print("\n1. Valores em falta por coluna (NaN, -1 e strings de missing):")
    print(missing_report.to_string(index=False))
    print(f"Total geral de células em falta: {missing_report['total_falta'].sum()}")

    # 2. Distribuição do Target
    print("\n2. Distribuição do Target:")
    print(df[TARGET_COL].value_counts(dropna=False))

    # 3. Cardinalidade das variáveis categóricas
    print("\n3. Cardinalidade das variáveis categóricas:")
    cat_cols = df.select_dtypes(exclude=['number']).columns
    for col in cat_cols:
        if col != TARGET_COL:
            print(f"  {col}: {df[col].nunique()} categorias únicas")

    # 4. Resumo por feature
    print("\n4. Detalhes e Opções de cada Feature:")
    for col in df.columns:
        if col == TARGET_COL:
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            print(f"  [{col}] Numérica | Min: {df[col].min():.2f} | Max: {df[col].max():.2f} | Média: {df[col].mean():.2f}")
        else:
            vals = df[col].dropna().unique()
            preview = list(vals[:5]) if len(vals) > 10 else list(vals)
            suffix = "..." if len(vals) > 10 else ""
            print(f"  [{col}] Categórica ({len(vals)} opções): {preview}{suffix}")

    print("-" * 35 + "\n")
    return missing_report


def plot_city_distribution(df: pd.DataFrame, save_path, threshold: float = 0.90):
    """Gera o gráfico de cidades com linha de corte e legenda para >= 90%."""
    city_counts = df['city'].value_counts()
    cum_pct = city_counts.cumsum() / len(df)

    n_cities = int((cum_pct < threshold).sum()) + 1
    pct_real = cum_pct.iloc[n_cities - 1] * 100
    total_cities = len(city_counts)

    colors = ['teal' if i < n_cities else 'lightcoral' for i in range(total_cities)]

    plt.figure(figsize=(12, 5))
    plt.bar(city_counts.index, city_counts.values, color=colors, width=0.55)
    plt.axvline(x=n_cities - 0.5, color='darkred', linestyle='--', linewidth=1.5)

    legend_handles = [
        Patch(facecolor='teal', label=f'Top {n_cities} cidades ({pct_real:.2f}%)'),
        Patch(facecolor='lightcoral', label=f'Restantes {total_cities - n_cities} cidades -> Other ({100 - pct_real:.2f}%)'),
        plt.Line2D([0], [0], color='darkred', linestyle='--', linewidth=1.5,
                   label=f'Corte ≥ {int(threshold * 100)}%: {n_cities} de {total_cities} cidades')
    ]
    plt.legend(handles=legend_handles, loc='upper right', frameon=True)

    plt.title('Distribuição Original de Cidades (Justificação do agrupamento em Other)')
    plt.xlabel('city')
    plt.ylabel('Contagem')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches='tight')
    plt.close()


def clean_data(df: pd.DataFrame, city_threshold: float | None = 0.90) -> pd.DataFrame:
    """Limpa os dados. Se city_threshold=None, mantém todas as cidades."""
    df = df.copy()

    # 0. Verificar amostras duplicadas
    n_dups = int(df.duplicated().sum())
    if n_dups == 0:
        print("Verificação de duplicados: 0 amostras duplicadas encontradas.")
    else:
        print(f"Verificação de duplicados: {n_dups} amostras duplicadas encontradas e removidas.")
        df = df.drop_duplicates().reset_index(drop=True)

    # 1. Agrupar em 'Other' apenas se city_threshold for definido (< 1.0)
    if 'city' in df.columns and city_threshold is not None and city_threshold < 1.0:
        city_counts = df['city'].value_counts()
        cum_pct = city_counts.cumsum() / len(df)
        n_cities = int((cum_pct < city_threshold).sum()) + 1
        cidades_frequentes = city_counts.index[:n_cities]
        df['city'] = df['city'].where(df['city'].isin(cidades_frequentes), 'Other')

    # 2. Tratar valores em falta (sem data leakage antes dos splits)
    cat_cols = [c for c in df.select_dtypes(exclude=['number']).columns if c != TARGET_COL]
    for col in cat_cols:
        df[col] = df[col].fillna('Unknown')

    # 3. Mapeamento do Target
    target_map = {'Low': 0, 'Moderate': 1, 'High': 2}
    df[TARGET_COL] = df[TARGET_COL].map(target_map)

    # 4. Mapeamento Binário e Ordinal
    if 'family_history_diabetes' in df.columns:
        df['family_history_diabetes'] = df['family_history_diabetes'].map({'No': 0, 'Yes': 1})

    if 'physical_activity_level' in df.columns:
        df['physical_activity_level'] = df['physical_activity_level'].map({
            'Sedentary': 0,
            'Moderate': 1,
            'Active': 2
        })

    # 5. One-Hot Encoding das restantes categóricas nominais (drop_first evita colinearidade)
    onehot_cols = [
        c for c in ['gender', 'city', 'diet_type', 'smoking_status',
                    'alcohol_consumption', 'income_bracket']
        if c in df.columns
    ]
    df = pd.get_dummies(df, columns=onehot_cols, drop_first=True, dtype=int)

    # 6. Colocar 'city_Other' no final do bloco 'city_*' (se existir)
    if 'city_Other' in df.columns:
        cols = list(df.columns)
        cols.remove('city_Other')
        last_city_idx = max(i for i, c in enumerate(cols) if c.startswith('city_'))
        cols.insert(last_city_idx + 1, 'city_Other')
        df = df[cols]

    return df


def save_clean(df: pd.DataFrame, path=DATA_CLEAN):
    """Guarda o DataFrame limpo no caminho especificado e imprime as colunas finais."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    print(f"\nDados limpos guardados em: {path}")
    print(f"Novo Shape: {df.shape}")
    print(f"Colunas finais ({len(df.columns)}):")
    for i, col in enumerate(df.columns, 1):
        print(f"  {i:02d}. {col}")