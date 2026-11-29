"""
FICHEIRO: 02_make_splits.py
OBJETIVO: Criar os ficheiros de splits.

O QUE DEVE FAZER (Executar de cima a baixo):
1. Carregar os dados limpos (DATA_CLEAN).
2. Chamar a função src.splits.make_splits(df).
3. Gerar os ficheiros .npz para todas as seeds definidas no config.
"""

'''
Criados 15 splits (Treino: 9000 | Val: 3000 | Teste: 3000)

--- Verificação do split_000 ---
  Treino    :  9000 amostras | Proporção das classes (%): {0: 60.0, 1: 25.0, 2: 15.0}
  Validação :  3000 amostras | Proporção das classes (%): {0: 60.0, 1: 25.0, 2: 15.0}
  Teste     :  3000 amostras | Proporção das classes (%): {0: 60.0, 1: 25.0, 2: 15.0}
  '''

import os
import sys
import pandas as pd

# Fallback caso seja executado diretamente (python scripts/02_make_splits.py)
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from config import DATA_CLEAN
from src.splits import make_splits, load_split


def run_make_splits():
    # 1. Carregar dados limpos
    if not DATA_CLEAN.exists():
        raise FileNotFoundError(
            f"Ficheiro não encontrado: {DATA_CLEAN}. Corre primeiro: python -m scripts.01_eda"
        )

    print(f"A carregar dados limpos de: {DATA_CLEAN}")
    df = pd.read_csv(DATA_CLEAN)
    print(f"Dataset carregado com shape: {df.shape}")

    # 2. Gerar e guardar todos os splits (.npz) para as seeds do config.py
    make_splits(df)

    # 3. Verificação rápida no split_000 (tamanhos e estratificação)
    X_train, y_train, X_val, y_val, X_test, y_test = load_split(0, df)

    print("\n--- Verificação do split_000 ---")
    for name, y_part in [("Treino", y_train), ("Validação", y_val), ("Teste", y_test)]:
        pct = (y_part.value_counts(normalize=True).sort_index() * 100).round(2).to_dict()
        print(f"  {name:10s}: {len(y_part):5d} amostras | Proporção das classes (%): {pct}")


if __name__ == "__main__":
    run_make_splits()