"""
FICHEIRO: 03_experiments.py
OBJETIVO: Treinar, otimizar (Optuna) e avaliar todos os modelos.

O QUE DEVE FAZER (Executar de cima a baixo):
1. Ler os filtros de execução (quais splits, cenários e modelos correr agora).
2. Loop sobre os splits, cenários e modelos.
3. Para cada combinação:
   a) Carregar os dados do split.
   b) Criar o Pipeline (features + modelo).
   c) Usar Optuna para encontrar os melhores parâmetros (fit no treino, avaliação na validação).
   d) Treinar o melhor modelo no treino.
   e) Prever no teste e calcular as métricas (src.metrics).
   f) Guardar os resultados no ficheiro results/metrics.csv e as previsões em results/predictions/.
   g) Se a combinação já existir no csv, saltar (checkpoint).
"""

import json
import os
import sys
import time
import warnings

import numpy as np
import optuna
import pandas as pd
from sklearn.metrics import f1_score

# Fallback caso seja executado diretamente
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from config import (
    DATA_CLEAN,
    METRICS_CSV,
    MODELS,
    N_TRIALS,
    PREDICTIONS_DIR,
    RESULTS_DIR,
    SCENARIOS,
    SEEDS,
)
from src.features import get_preprocessor
from src.metrics import compute_metrics, get_model_scores
from src.models import get_model, get_param_space, suggest_params
from src.splits import load_split

# Silenciar logs verbosos do Optuna e warnings menores de convergência
optuna.logging.set_verbosity(optuna.logging.WARNING)
warnings.filterwarnings("ignore", category=UserWarning)


# ---------------------------------------------------------
# CONFIGURAÇÃO DE LOTES (EDITAR CONFORME A FASE DE TESTE)
# ---------------------------------------------------------
# Sugestão: começa com um piloto rápido (ex: SPLITS_TO_RUN = [0])
# Quando validares que tudo corre bem, muda para SEEDS (0..14).
SPLITS_TO_RUN = SEEDS
SCENARIOS_TO_RUN = SCENARIOS
MODELS_TO_RUN = MODELS


# ---------------------------------------------------------
# FUNÇÕES DE CHECKPOINT E GRAVAÇÃO
# ---------------------------------------------------------

def load_completed_runs() -> set[tuple[int, str, str]]:
    """Lê o metrics.csv existente para ignorar experiências já concluídas."""
    if not METRICS_CSV.exists():
        return set()
    df_done = pd.read_csv(METRICS_CSV)
    return set(
        zip(
            df_done["split_id"].astype(int),
            df_done["scenario"].astype(str),
            df_done["model"].astype(str),
        )
    )


def append_metric_row(row: dict) -> None:
    """Acrescenta uma linha ao results/metrics.csv de forma incremental."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df_row = pd.DataFrame([row])
    write_header = not METRICS_CSV.exists()
    df_row.to_csv(METRICS_CSV, mode="a", header=write_header, index=False)


# ---------------------------------------------------------
# TUNING COM OPTUNA (CONJUNTO DE VALIDAÇÃO)
# ---------------------------------------------------------

def tune_hyperparameters(
    model_name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    seed: int,
    n_trials: int = N_TRIALS,
) -> tuple[dict, float]:
    """
    Otimiza hiperparâmetros no conjunto de validação maximizando F1-Macro.
    Se o modelo não tiver espaço de parâmetros no config.py, devolve {}.
    """
    space = get_param_space(model_name)
    if not space:
        model = get_model(model_name, params={}, random_state=seed)
        model.fit(X_train, y_train)
        val_pred = model.predict(X_val)
        val_f1 = float(f1_score(y_val, val_pred, average="macro", zero_division=0))
        return {}, val_f1

    def objective(trial):
        params = suggest_params(trial, model_name)
        model = get_model(model_name, params=params, random_state=seed)
        model.fit(X_train, y_train)
        val_pred = model.predict(X_val)
        return float(f1_score(y_val, val_pred, average="macro", zero_division=0))

    sampler = optuna.samplers.TPESampler(seed=seed)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    return study.best_params, float(study.best_value)


# ---------------------------------------------------------
# LOOP PRINCIPAL DE EXPERIÊNCIAS
# ---------------------------------------------------------

def run_experiments():
    if not DATA_CLEAN.exists():
        raise FileNotFoundError(
            f"Dataset limpo não encontrado: {DATA_CLEAN}. Corre primeiro: python -m scripts.01_eda"
        )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(DATA_CLEAN)
    completed = load_completed_runs()

    total_planned = len(SPLITS_TO_RUN) * len(SCENARIOS_TO_RUN) * len(MODELS_TO_RUN)
    print(f"Experiências planeadas: {total_planned} | Já concluídas (checkpoint): {len(completed)}")

    run_counter = 0

    for split_id in SPLITS_TO_RUN:
        seed = SEEDS[split_id] if split_id < len(SEEDS) else split_id
        X_train, y_train, X_val, y_val, X_test, y_test = load_split(split_id, df)

        y_train_arr = y_train.values
        y_val_arr = y_val.values
        y_test_arr = y_test.values

        for scenario in SCENARIOS_TO_RUN:
            # Verifica se há pelo menos um modelo por correr neste (split, scenario)
            pending_models = [
                m for m in MODELS_TO_RUN if (split_id, scenario, m) not in completed
            ]
            if not pending_models:
                continue

            # Ajustar pré-processador APENAS no treino (zero data leakage)
            preprocessor = get_preprocessor(scenario)
            X_train_t = preprocessor.fit_transform(X_train, y_train_arr)
            X_val_t = preprocessor.transform(X_val)
            X_test_t = preprocessor.transform(X_test)
            n_features_after = int(X_train_t.shape[1])

            for model_name in pending_models:
                run_counter += 1
                t0 = time.perf_counter()

                # 1. Tuning na validação
                best_params, val_f1 = tune_hyperparameters(
                    model_name=model_name,
                    X_train=X_train_arr if False else X_train_t,
                    y_train=y_train_arr,
                    X_val=X_val_t,
                    y_val=y_val_arr,
                    seed=seed,
                )

                # 2. Treinar modelo final com os melhores hiperparâmetros e avaliar no Teste
                final_model = get_model(model_name, params=best_params, random_state=seed)
                final_model.fit(X_train_t, y_train_arr)

                y_pred = final_model.predict(X_test_t)
                y_score = get_model_scores(final_model, X_test_t)
                metrics = compute_metrics(y_test_arr, y_pred, y_score)

                elapsed = time.perf_counter() - t0

                # 3. Guardar previsões (.npz) para matrizes de confusão, curvas ROC e análise de erros
                pred_path = PREDICTIONS_DIR / f"pred_s{split_id:03d}_{scenario}_{model_name}.npz"
                np.savez_compressed(
                    pred_path,
                    y_true=y_test_arr,
                    y_pred=y_pred,
                    y_score=y_score if y_score is not None else np.array([]),
                )

                # 4. Guardar linha no results/metrics.csv (checkpoint)
                row = {
                    "split_id": split_id,
                    "seed": seed,
                    "scenario": scenario,
                    "model": model_name,
                    "n_features": n_features_after,
                    "val_f1_macro": val_f1,
                    **metrics,
                    "time_s": round(elapsed, 2),
                    "best_params": json.dumps(best_params),
                }
                append_metric_row(row)
                completed.add((split_id, scenario, model_name))

                print(
                    f"[split={split_id:02d} | {scenario:11s} | {model_name:10s}] "
                    f"F1={metrics['f1_macro']:.4f} | AUC={metrics['roc_auc_ovr']:.4f} | "
                    f"Acc={metrics['accuracy']:.4f} | {elapsed:.1f}s"
                )

    print(f"\nConcluído! Resultados guardados em: {METRICS_CSV}")


if __name__ == "__main__":
    run_experiments()