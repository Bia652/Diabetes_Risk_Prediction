"""
FICHEIRO: 04_aggregate.py
OBJETIVO: Agregar resultados e gerar gráficos para o relatório.

O QUE DEVE FAZER (Executar de cima a baixo):
1. Ler o ficheiro results/metrics.csv e a pasta de predições.
2. Calcular médias, medianas, desvio-padrão e IQR por (cenário, modelo).
3. Realizar testes estatísticos (Shapiro, ANOVA, Wilcoxon) para comparar os modelos.
4. Gerar e guardar as figuras finais em FIGS_MODELS e FIGS_ERRORS:
   - Boxplots comparativos de F1 e ROC-AUC.
   - Heatmaps de performance (Modelo x Cenário).
   - Matriz de confusão do melhor modelo.
   - Curvas ROC.
"""