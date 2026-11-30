"""
FICHEIRO: metrics.py
OBJETIVO: Calcular todas as métricas de avaliação de forma uniforme.

FUNÇÕES A IMPLEMENTAR:
1. compute_metrics(y_true, y_pred, y_proba) -> dict:
   - Calcula as métricas usando sklearn.metrics.
   - Deve devolver um dicionário com:
     - accuracy
     - precision (macro e weighted)
     - recall/sensitivity (macro e por classe)
     - f1_score (macro e por classe)
     - specificity (por classe, calculado manualmente como TN / (TN + FP))
     - roc_auc (One-vs-Rest macro)
"""

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def _softmax(scores: np.ndarray) -> np.ndarray:
    """Converte scores contínuos (ex: decision_function de SVM) em probabilidades."""
    scores = np.asarray(scores, dtype=float)
    shifted = scores - np.max(scores, axis=1, keepdims=True)
    exp_s = np.exp(shifted)
    return exp_s / np.sum(exp_s, axis=1, keepdims=True)


def get_model_scores(model, X) -> np.ndarray | None:
    """
    Extrai probabilidades (ou scores convertidos via softmax) de um modelo treinado
    para o cálculo de ROC-AUC One-vs-Rest.
    """
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)
    elif hasattr(model, "decision_function"):
        scores = model.decision_function(X)
        if scores.ndim == 2:
            return _softmax(scores)
    return None


def compute_specificity_per_class(cm: np.ndarray) -> np.ndarray:
    """
    Calcula a especificidade (TN / (TN + FP)) para cada classe
    a partir da matriz de confusão.
    """
    total = cm.sum()
    tp = np.diag(cm)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp
    tn = total - (tp + fp + fn)

    denom = tn + fp
    return np.where(denom > 0, tn / denom, 0.0)


def compute_metrics(
    y_true,
    y_pred,
    y_score: np.ndarray | None = None,
    labels: list[int] = [0, 1, 2],
) -> dict[str, float]:
    """
    Calcula as métricas multiclasse e devolve um dicionário plano
    pronto a guardar no results/metrics.csv.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    cm = confusion_matrix(y_true, y_pred, labels=labels)
    spec_per_class = compute_specificity_per_class(cm)
    recall_per_class = recall_score(
        y_true, y_pred, labels=labels, average=None, zero_division=0
    )
    f1_per_class = f1_score(
        y_true, y_pred, labels=labels, average=None, zero_division=0
    )

    # ROC-AUC One-vs-Rest (Macro)
    roc_auc = np.nan
    if y_score is not None:
        try:
            roc_auc = float(
                roc_auc_score(
                    y_true,
                    y_score,
                    multi_class="ovr",
                    average="macro",
                    labels=labels,
                )
            )
        except ValueError:
            roc_auc = np.nan

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(
            precision_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "recall_macro": float(
            recall_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "specificity_macro": float(np.mean(spec_per_class)),
        "f1_macro": float(
            f1_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "roc_auc_ovr": roc_auc,
        # Métricas específicas da classe crítica 'High' (classe 2)
        "recall_high": float(recall_per_class[2]),
        "specificity_high": float(spec_per_class[2]),
        "f1_high": float(f1_per_class[2]),
    }