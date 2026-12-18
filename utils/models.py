# Nota (IA Generativa): Ferramentas de IA foram usadas como apoio para melhorar e formatar este código. Toda a lógica e resultados foram validados.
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

## --- MINIMUM DISTANCE CLASSIFIER (Euclidiano & Mahalanobis) --- ##
# Classificador de Distância Mínima (Linear Discriminant Classifier) que suporta métrica 'euclidean' e 'mahalanobis'.
class MinimumDistanceClassifier(BaseEstimator, ClassifierMixin):
    def __init__(self, metric: str = "euclidean"):
        self.metric = metric

    def fit(self, X, y):
        X = np.asarray(X, dtype = float)
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        n_classes = len(self.classes_)
        n_features = X.shape[1]

        # Médias por classe (m_k)
        self.means_ = np.zeros((n_classes, n_features))
        for idx, c in enumerate(self.classes_):
            self.means_[idx] = X[y == c].mean(axis = 0)

        if self.metric == "euclidean":
            self.weights_ = self.means_
            self.biases_ = -0.5 * np.sum(self.means_ ** 2, axis=1)

        elif self.metric == "mahalanobis":
            # Covariância pooled intra-classes: C
            cov = np.zeros((n_features, n_features))
            for idx, c in enumerate(self.classes_):
                diff = X[y == c] - self.means_[idx]
                cov += diff.T @ diff
            cov /= max(len(X) - n_classes, 1)

            # Pseudo-inversa para estabilidade numérica se houver colinearidade
            cov_inv = np.linalg.pinv(cov)

            self.weights_ = (cov_inv @ self.means_.T).T
            self.biases_ = -0.5 * np.sum(self.means_ * self.weights_, axis=1)

        else:
            raise ValueError(
                f"Métrica inválida: '{self.metric}'. Usar 'euclidean' ou 'mahalanobis'."
            )

        return self

    # Devole os valores das funções discriminantes g_k(x) para cada classe
    def decision_function(self, X):
        X = np.asarray(X, dtype = float)
        return X @ self.weights_.T + self.biases_

    # Seleciona a classe com maior valor discriminante g_k(x)
    def predict(self, X):
        scores = self.decision_function(X)
        return self.classes_[np.argmax(scores, axis = 1)]

    # Converte g_k(x) em probabilidades via softmax (útil para ROC-AUC OvR)
    def predict_proba(self, X):
        scores = self.decision_function(X)
        shifted = scores - np.max(scores, axis = 1, keepdims = True)
        exp_scores = np.exp(shifted)
        return exp_scores / np.sum(exp_scores, axis = 1, keepdims = True)


# Recebe o nome do modelo (como string) e devolve o estimador ainda não treinado com os hiperparâmetros passados
def get_model(name: str, params: dict | None = None, random_state: int = 42):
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
         return LinearSVC(random_state = random_state, dual = "auto", max_iter = 5000, **params)

    elif name == "svm_rbf":
        return SVC(kernel="rbf", random_state = random_state, **params)

    elif name == "adaboost":
        return AdaBoostClassifier(random_state = random_state, **params)

    elif name == "rf":
        return RandomForestClassifier(random_state = random_state, n_jobs = -1, **params)

    elif name == "dt":
        return DecisionTreeClassifier(random_state = random_state, **params)

    else:
        raise ValueError(f"Modelo desconhecido: '{name}'.")


## --- FUNÇÕES DE HIPERPARÂMETROS --- ##
def get_param_space(name: str) -> dict:
    return PARAM_SPACES.get(name, {})

# Lê o PARAM_SPACES do config.py e sugere automaticamente os hiperparâmetros correspondentes num trial do Optuna.
def suggest_params(trial, name: str) -> dict:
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
                    param_name, float(low), float(high), log = use_log
                )

    return suggested