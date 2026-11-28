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