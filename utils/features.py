# Nota (IA Generativa): Ferramentas de IA foram usadas como apoio para melhorar e formatar este código. Toda a lógica e resultados foram validados.
import numpy as np
from scipy.stats import kruskal
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.feature_selection import SelectKBest
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# Calcula a estatística H de Kruskal-Wallis para cada feature entre as classes do target (alternativa não-paramétrica à ANOVA)
def _kruskal_score(X: np.ndarray, y: np.ndarray):
    X = np.asarray(X)
    y = np.asarray(y)
    classes = np.unique(y)

    scores = np.zeros(X.shape[1])
    pvalues = np.ones(X.shape[1])

    # Em cada coluna, separa os valores por classe
    for i in range(X.shape[1]):
        groups = [X[y == c, i] for c in classes]
        # Se a feature for constante em todos os grupos, atribui score 0 e p-value 1 (não significativa)
        if np.all(X[:, i] == X[0, i]):
            scores[i] = 0.0
            pvalues[i] = 1.0
        else:
            stat, pval = kruskal(*groups)
            scores[i] = 0.0 if np.isnan(stat) else stat
            pvalues[i] = 1.0 if np.isnan(pval) else pval

    return scores, pvalues

# Calcula o ROC-AUC univariado (One-vs-Rest macro) para cada feature. Usa max(auc, 1 - auc) para que correlações negativas fortes também sejam valorizadas
def _univariate_auc_score(X: np.ndarray, y: np.ndarray):
    X = np.asarray(X)
    y = np.asarray(y)
    classes = np.unique(y)

    scores = np.zeros(X.shape[1])
    for i in range(X.shape[1]):
        col = X[:, i]
        # Se a feature for constante, atribui score 0.5 (aleatório)
        if np.all(col == col[0]):
            scores[i] = 0.5
            continue

        aucs = []
        # Faz média do AUC para cada classe
        for c in classes:
            y_bin = (y == c).astype(int)
            auc = roc_auc_score(y_bin, col)
            aucs.append(max(auc, 1.0 - auc))
        scores[i] = float(np.mean(aucs))

    return scores, np.zeros(X.shape[1])

# Filtro de correlação personalizado
class CorrelationFilter(BaseEstimator, TransformerMixin):
    # Mantém apenas features com |corr(feature, target)| >= min_target_corr.
    # Remove features redundantes entre si (|corr(i, j)| > max_feature_corr), mantendo a que tem maior correlação com o target.
    
    # Guarda os limiares mínimos de correlação com o target e máximo de redundância entre features
    def __init__(self, min_target_corr: float = 0.10, max_feature_corr: float = 0.85):
        self.min_target_corr = min_target_corr
        self.max_feature_corr = max_feature_corr

    def fit(self, X, y=None):
        X_arr = np.asarray(X, dtype = float)
        n_features = X_arr.shape[1]

        # Correlação de cada feature com o target
        if y is not None:
            y_arr = np.asarray(y, dtype = float)
            target_corr = np.array([
                abs(np.corrcoef(X_arr[:, i], y_arr)[0, 1])
                if np.std(X_arr[:, i]) > 0 else 0.0
                for i in range(n_features)
            ])
            target_corr = np.nan_to_num(target_corr, nan = 0.0)
        else:
            target_corr = np.ones(n_features)

        # Filtrar features irrelevantes (|r| < min_target_corr)
        relevant = [i for i in range(n_features) if target_corr[i] >= self.min_target_corr]
        if not relevant:  # Fallback de segurança
            relevant = [int(np.argmax(target_corr))]

        # Remover redundância apenas entre as features relevantes
        corr_matrix = np.abs(np.corrcoef(X_arr, rowvar = False))
        corr_matrix = np.nan_to_num(corr_matrix, nan = 0.0)

        to_drop = set()
        for idx_a in range(len(relevant)):
            i = relevant[idx_a]
            if i in to_drop:
                continue
            for idx_b in range(idx_a + 1, len(relevant)):
                j = relevant[idx_b]
                if j in to_drop:
                    continue
                if corr_matrix[i, j] > self.max_feature_corr:
                    if target_corr[i] >= target_corr[j]:
                        to_drop.add(j)
                    else:
                        to_drop.add(i)
                        break

        self.keep_indices_ = [i for i in relevant if i not in to_drop]
        return self

    def transform(self, X):
        X_arr = np.asarray(X)
        return X_arr[:, self.keep_indices_]

# Constrói pipelines por cenário
def get_preprocessor(scenario: str) -> Pipeline:
    if scenario == "all":
        return Pipeline([
            ("scaler", StandardScaler()),
        ])

    elif scenario == "corr_filter":
        return Pipeline([
            ("scaler", StandardScaler()),
            ("corr_filter", CorrelationFilter(min_target_corr = 0.10, max_feature_corr = 0.85)),
        ])

    elif scenario == "kw_top10":
        return Pipeline([
            ("scaler", StandardScaler()),
            ("select", SelectKBest(score_func = _kruskal_score, k = 10)),
        ])

    elif scenario == "auc_top10":
        return Pipeline([
            ("scaler", StandardScaler()),
            ("select", SelectKBest(score_func = _univariate_auc_score, k = 10)),
        ])

    elif scenario == "pca":
        return Pipeline([
            ("scaler", StandardScaler()),
            ("pca", PCA(n_components = 0.80, random_state = 42)),
        ])

    elif scenario == "lda":
        return Pipeline([
            ("scaler", StandardScaler()),
            ("lda", LinearDiscriminantAnalysis(n_components = 2)),
        ])

    else:
        raise ValueError(
            f"Cenário desconhecido: '{scenario}'. "
            "Opções válidas: 'all', 'corr_filter', 'kw_top10', 'auc_top10', 'pca', 'lda'."
        )