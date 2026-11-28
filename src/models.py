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