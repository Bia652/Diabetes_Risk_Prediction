# Nota (IA Generativa): Ferramentas de IA foram usadas como apoio para melhorar e formatar este código. Toda a lógica e resultados foram validados.
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

# Converte scores contínuos em probabilidades que somam 1 por amostra
def _softmax(scores: np.ndarray) -> np.ndarray:
    scores = np.asarray(scores, dtype = float)
    shifted = scores - np.max(scores, axis = 1, keepdims = True)
    exp_s = np.exp(shifted)
    return exp_s / np.sum(exp_s, axis = 1, keepdims = True)

# Obtém probabilidades (ou equivalentes via softmax) de qualquer modelo treinado para calcular o ROC-AUC
def get_model_scores(model, X) -> np.ndarray | None:
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)
    elif hasattr(model, "decision_function"):
        scores = model.decision_function(X)
        if scores.ndim == 2:
            return _softmax(scores)
    return None

# Calcula a especificidade para cada classe a partir da matriz de confusão.
def compute_specificity_per_class(cm: np.ndarray) -> np.ndarray:
    total = cm.sum()
    tp = np.diag(cm)
    fp = cm.sum(axis = 0) - tp
    fn = cm.sum(axis = 1) - tp
    tn = total - (tp + fp + fn)

    denom = tn + fp
    return np.where(denom > 0, tn / denom, 0.0)

# Agrega todas as métricas multiclasse
def compute_metrics(
    y_true,
    y_pred,
    y_score: np.ndarray | None = None,
    labels: list[int] = [0, 1, 2],
) -> dict[str, float]:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    cm = confusion_matrix(y_true, y_pred, labels=labels)
    spec_per_class = compute_specificity_per_class(cm)
    recall_per_class = recall_score(
        y_true, y_pred, labels = labels, average = None, zero_division = 0
    )
    f1_per_class = f1_score(
        y_true, y_pred, labels = labels, average = None, zero_division = 0
    )

    # ROC-AUC One-vs-Rest (Macro)
    roc_auc = np.nan
    if y_score is not None:
        try:
            roc_auc = float(
                roc_auc_score(
                    y_true,
                    y_score,
                    multi_class = "ovr",
                    average = "macro",
                    labels = labels,
                )
            )
        except ValueError:
            roc_auc = np.nan

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(
            precision_score(y_true, y_pred, average = "macro", zero_division = 0)
        ),
        "recall_macro": float(
            recall_score(y_true, y_pred, average = "macro", zero_division = 0)
        ),
        "specificity_macro": float(np.mean(spec_per_class)),
        "f1_macro": float(
            f1_score(y_true, y_pred, average = "macro", zero_division = 0)
        ),
        "roc_auc_ovr": roc_auc,
        # Métricas específicas da classe crítica 'High' (classe 2)
        "recall_high": float(recall_per_class[2]),
        "specificity_high": float(spec_per_class[2]),
        "f1_high": float(f1_per_class[2]),
    }