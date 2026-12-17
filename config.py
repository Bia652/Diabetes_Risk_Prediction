import os
from pathlib import Path

# ---------------------------------------------------------
# 1. CAMINHOS (PATHS)
# ---------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_RAW = BASE_DIR / "data" / "raw" / "diabetes_risk.csv"
DATA_CLEAN = BASE_DIR / "data" / "processed" / "clean.csv"
DATA_CLEAN_ALL = DATA_CLEAN.parent / "clean_all.csv"
SPLITS_DIR = BASE_DIR / "data" / "splits"

RESULTS_DIR = BASE_DIR / "results"
METRICS_CSV = RESULTS_DIR / "metrics.csv"
PREDICTIONS_DIR = RESULTS_DIR / "predictions"
SUMMARY_DIR = RESULTS_DIR / "summary"

FIGS_DIR = BASE_DIR / "figs"
FIGS_EDA = FIGS_DIR / "1eda"
FIGS_FEATURES = FIGS_DIR / "2features"
FIGS_MODELS = FIGS_DIR / "models"
FIGS_ERRORS = FIGS_DIR / "errors"

# ---------------------------------------------------------
# 2. CONFIGURAÇÕES DOS DADOS E SPLITS
# ---------------------------------------------------------
TARGET_COL = "diabetes_risk"
N_SPLITS = 15       # Número de repetições com seeds diferentes
TEST_SIZE = 0.2     # 20% para teste
VAL_SIZE = 0.25     # 25% do treino+val (ou seja 20% do total para validação)
SEEDS = list(range(N_SPLITS)) # [0, 1, 2, ..., 14]

# ---------------------------------------------------------
# 3. CENÁRIOS E MODELOS
# ---------------------------------------------------------
SCENARIOS = [
    "all",          # Todas as features
    "corr_filter",  # Filtro de correlação
    "kw_top10",     # Kruskal-Wallis Top 10
    "auc_top10",    # ROC-AUC Top 10
    "pca",          # PCA
    "lda"           # LDA
]

MODELS = [
    "min_dist",     # Minimum Distance (Custom)
    "fisher_lda",   # Fisher LDA
    "bayes",        # Bayes não-Naive (QDA)
    "knn",          # K-Nearest Neighbors
    "svm_linear",   # SVM Linear
    "svm_rbf",      # SVM Não-Linear (RBF)
    "adaboost",     # AdaBoost
    "rf",           # Random Forest
    "dt"            # Decision Tree
]

# ---------------------------------------------------------
# 4. TUNING COM OPTUNA
# ---------------------------------------------------------
N_TRIALS = 15 # Número de trials do Optuna por modelo/cenário no conjunto de validação

# ---------------------------------------------------------
# 5. GRIDS DE HIPERPARÂMETROS
# ---------------------------------------------------------
# Estes dicionários serão lidos pelo models.py para saber que valores sugerir ao Optuna
PARAM_SPACES = {
    "knn": {
        "n_neighbors": (3, 15),         # Inteiro entre 3 e 15
        "weights": ["uniform", "distance"],
        "metric": ["euclidean", "manhattan"]
    },
    "svm_linear": {
        "C": (0.01, 10.0),              # Float logarítmico (1e-2 a 1e2)
    },
    "svm_rbf": {
        "C": (0.1, 100.0),
        "gamma": ["scale", "auto"]
    },
    "rf": {
        "n_estimators": (50, 300),
        "max_depth": (3, 30),
        "min_samples_split": (2, 10)
    },
    "dt": {
        "max_depth": (3, 30),
        "min_samples_split": (2, 10),
        "criterion": ["gini", "entropy"]
    },
    "adaboost": {
        "n_estimators": (50, 300),
        "learning_rate": (0.01, 1.0)
    },
    "min_dist": {"metric": ["euclidean", "mahalanobis"]}
    # Nota: Modelos como Fisher LDA (standard) não têm parâmetros para testar.
}