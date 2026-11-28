"""
FICHEIRO: splits.py
OBJETIVO: Criar e carregar as divisões de treino, validação e teste.

FUNÇÕES A IMPLEMENTAR:
1. make_splits(df):
   - Usa o StratifiedShuffleSplit do sklearn duas vezes (uma para isolar o teste, outra para isolar a validação do treino).
   - Garante que a proporção das classes é mantida.
   - Guarda os índices (train_idx, val_idx, test_idx) num ficheiro .npz dentro de SPLITS_DIR para cada seed.

2. load_split(split_id, df):
   - Lê o ficheiro .npz correspondente à seed.
   - Devolve X_train, y_train, X_val, y_val, X_test, y_test.
"""