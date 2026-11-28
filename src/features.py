"""
FICHEIRO: features.py
OBJETIVO: Construir os pipelines de pré-processamento e redução de dimensionalidade.

FUNÇÕES A IMPLEMENTAR:
1. get_preprocessor(scenario) -> sklearn.pipeline.Pipeline:
   - Recebe o nome do cenário (ex: "all", "pca", "kw_top10").
   - Devolve um Pipeline do sklearn com os passos corretos:
     - StandardScaler (para normalizar).
     - Filtros (SelectKBest com Kruskal-Wallis, f_classif, etc.).
     - Redução (PCA ou LDA) se o cenário pedir.
   - NOTA CRÍTICA: Nunca aplicar fit no dataset todo, apenas no X_train.
"""