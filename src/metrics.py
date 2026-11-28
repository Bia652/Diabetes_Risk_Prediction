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