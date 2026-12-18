# Nota (IA Generativa): Ferramentas de IA foram usadas como apoio para melhorar e formatar este código. Toda a lógica e resultados foram validados.
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit
from config import SPLITS_DIR, TARGET_COL, SEEDS, TEST_SIZE, VAL_SIZE

# Função que cria splits estratificados (treino / validação / teste) para cada seed
def make_splits(
    df: pd.DataFrame,
    seeds: list[int] = SEEDS,
    test_size: float = TEST_SIZE,
    val_size: float = VAL_SIZE,
) -> None:
    SPLITS_DIR.mkdir(parents = True, exist_ok = True)

    y = df[TARGET_COL].values
    n_samples = len(df)

    for split_id, seed in enumerate(seeds):
        # Isolar Teste (ex: 20% do total)
        sss_test = StratifiedShuffleSplit(
            n_splits = 1, test_size = test_size, random_state = seed
        )
        train_val_idx, test_idx = next(sss_test.split(np.zeros(n_samples), y))

        # Isolar Validação a partir do restante (VAL_SIZE = 0.25 de 80% = 20% do total)
        sss_val = StratifiedShuffleSplit(
            n_splits = 1, test_size = val_size, random_state = seed
        )
        train_rel_idx, val_rel_idx = next(
            sss_val.split(np.zeros(len(train_val_idx)), y[train_val_idx])
        )

        # Converter índices relativos de volta para índices originais do DataFrame
        train_idx = train_val_idx[train_rel_idx]
        val_idx = train_val_idx[val_rel_idx]

        # Verificação de integridade (zero sobreposição e cobertura total)
        assert len(set(train_idx) & set(val_idx)) == 0, "Sobreposição treino/validação!"
        assert len(set(train_idx) & set(test_idx)) == 0, "Sobreposição treino/teste!"
        assert len(set(val_idx) & set(test_idx)) == 0, "Sobreposição validação/teste!"
        assert len(train_idx) + len(val_idx) + len(test_idx) == n_samples

        # Guardar os resultados em ficheiro .npz
        out_path = SPLITS_DIR / f"split_{split_id:03d}.npz"
        np.savez(
            out_path,
            train_idx = train_idx,
            val_idx = val_idx,
            test_idx = test_idx,
            seed = seed,
        )

    print(
        f"Criados {len(seeds)} splits em '{SPLITS_DIR}' "
        f"(Treino: {len(train_idx)} | Val: {len(val_idx)} | Teste: {len(test_idx)})"
    )


# Carrega o ficheiro do split com split_id
def load_split(split_id: int, df: pd.DataFrame):
    split_path = SPLITS_DIR / f"split_{split_id:03d}.npz"
    if not split_path.exists():
        raise FileNotFoundError(
            f"Split não encontrado: {split_path}. Corre primeiro: python -m scripts.02a_make_splits"
        )

    data = np.load(split_path)
    train_idx = data["train_idx"]
    val_idx = data["val_idx"]
    test_idx = data["test_idx"]

    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL]

    X_train, y_train = X.iloc[train_idx], y.iloc[train_idx]
    X_val, y_val = X.iloc[val_idx], y.iloc[val_idx]
    X_test, y_test = X.iloc[test_idx], y.iloc[test_idx]
    
    return X_train, y_train, X_val, y_val, X_test, y_test