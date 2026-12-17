"""
FICHEIRO: models.py
OBJETIVO: Definir os modelos e os seus hiperparâmetros.

O QUE DEVE CONTER:
1. class MinimumDistanceClassifier:
   - Implementação manual do classificador Minimum Distance (distância à média da classe).

2. get_model(name):
   - Devolve o modelo do sklearn não treinado.
   - Ex: se name == "rf", devolve RandomForestClassifier().
   - Ex: se name == "bayes", devolve QuadraticDiscriminantAnalysis() (Bayes não-Naive).

3. get_param_space(name):
   - Devolve o dicionário de hiperparâmetros para o Optuna testar (definido no config).
"""

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.discriminant_analysis import (
    LinearDiscriminantAnalysis,
    QuadraticDiscriminantAnalysis,
)
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import LinearSVC, SVC

from config import PARAM_SPACES


# ---------------------------------------------------------
# 1. MINIMUM DISTANCE CLASSIFIER (PL6: Euclidiano & Mahalanobis)
# ---------------------------------------------------------

class MinimumDistanceClassifier(BaseEstimator, ClassifierMixin):
    """
    Classificador de Distância Mínima (Linear Discriminant Classifier).
    Suporta métrica 'euclidean' e 'mahalanobis' (PL6).
    """

    def __init__(self, metric: str = "euclidean"):
        self.metric = metric

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        n_classes = len(self.classes_)
        n_features = X.shape[1]

        # Médias por classe (m_k)
        self.means_ = np.zeros((n_classes, n_features))
        for idx, c in enumerate(self.classes_):
            self.means_[idx] = X[y == c].mean(axis=0)

        if self.metric == "euclidean":
            # g_k(x) = m_k^T x - 0.5 * ||m_k||^2
            self.weights_ = self.means_
            self.biases_ = -0.5 * np.sum(self.means_ ** 2, axis=1)

        elif self.metric == "mahalanobis":
            # Covariância pooled intra-classes: C
            cov = np.zeros((n_features, n_features))
            for idx, c in enumerate(self.classes_):
                diff = X[y == c] - self.means_[idx]
                cov += diff.T @ diff
            cov /= max(len(X) - n_classes, 1)

            # Pseudo-inversa (pinv) para estabilidade numérica se houver colinearidade
            cov_inv = np.linalg.pinv(cov)

            # g_k(x) = (C^-1 m_k)^T x - 0.5 * m_k^T C^-1 m_k
            self.weights_ = (cov_inv @ self.means_.T).T
            self.biases_ = -0.5 * np.sum(self.means_ * self.weights_, axis=1)

        else:
            raise ValueError(
                f"Métrica inválida: '{self.metric}'. Usa 'euclidean' ou 'mahalanobis'."
            )

        return self

    def decision_function(self, X):
        """Devolve os valores das funções discriminantes g_k(x) para cada classe."""
        X = np.asarray(X, dtype=float)
        return X @ self.weights_.T + self.biases_

    def predict(self, X):
        """Seleciona a classe com maior valor discriminante g_k(x)."""
        scores = self.decision_function(X)
        return self.classes_[np.argmax(scores, axis=1)]

    def predict_proba(self, X):
        """Converte g_k(x) em probabilidades via softmax (útil para ROC-AUC OvR)."""
        scores = self.decision_function(X)
        shifted = scores - np.max(scores, axis=1, keepdims=True)
        exp_scores = np.exp(shifted)
        return exp_scores / np.sum(exp_scores, axis=1, keepdims=True)


# ---------------------------------------------------------
# 2. CONSTRUTOR DE MODELOS
# ---------------------------------------------------------

def get_model(name: str, params: dict | None = None, random_state: int = 42):
    """
    Devolve o estimador não treinado correspondente ao nome no config.py.
    """
    
    params = dict(params) if params else {}

    if name == "min_dist":
        return MinimumDistanceClassifier(**params)

    elif name == "fisher_lda":
        return LinearDiscriminantAnalysis(**params)

    elif name == "bayes":
        # Bayes não-Naive (QDA) com pequena regularização para evitar matrizes singulares
        params.setdefault("reg_param", 1e-4)
        return QuadraticDiscriminantAnalysis(**params)

    elif name == "knn":
        return KNeighborsClassifier(**params)

    elif name == "svm_linear":
         return LinearSVC(random_state=random_state, dual="auto", max_iter=5000, **params)

    elif name == "svm_rbf":
        return SVC(kernel="rbf", random_state=random_state, **params)

    elif name == "adaboost":
        return AdaBoostClassifier(random_state=random_state, **params)

    elif name == "rf":
        return RandomForestClassifier(random_state=random_state, n_jobs=-1, **params)

    elif name == "dt":
        return DecisionTreeClassifier(random_state=random_state, **params)

    else:
        raise ValueError(f"Modelo desconhecido: '{name}'.")


# ---------------------------------------------------------
# 3. ESPAÇOS DE HIPERPARÂMETROS (OPTUNA)
# ---------------------------------------------------------

def get_param_space(name: str) -> dict:
    """Devolve o dicionário de hiperparâmetros do config.py para o modelo pedido."""
    return PARAM_SPACES.get(name, {})


def suggest_params(trial, name: str) -> dict:
    """
    Lê o PARAM_SPACES do config.py e sugere automaticamente os hiperparâmetros
    correspondentes num trial do Optuna.
    """
    space = get_param_space(name)
    suggested = {}

    for param_name, bounds in space.items():
        if isinstance(bounds, list):
            suggested[param_name] = trial.suggest_categorical(param_name, bounds)
        elif isinstance(bounds, tuple) and len(bounds) == 2:
            low, high = bounds
            if isinstance(low, int) and isinstance(high, int):
                suggested[param_name] = trial.suggest_int(param_name, low, high)
            else:
                use_log = param_name in {"C", "learning_rate"}
                suggested[param_name] = trial.suggest_float(
                    param_name, float(low), float(high), log=use_log
                )

    return suggested