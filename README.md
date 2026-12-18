# Diabetes Risk Prediction — Machine Learning 2026/2027

Projeto de Aprendizagem Computacional / Machine Learning (DEI-FCTUC, 2026/2027).

**Tarefa:** Classificação supervisionada de risco de diabetes em três classes (`Low`, `Moderate`, `High`), com base em 17 features demográficas, lifestyle e clínicas de 15 000 pacientes sintéticos.

**Dataset:** [Kaggle - Diabetes Risk Prediction](https://www.kaggle.com/datasets/mansiaggarwal88/diabetes-risk-prediction)

## Objetivo

Desenvolver e comparar pipelines de machine learning para prever o nível de risco de diabetes, avaliando sistematicamente:
- **Cenários de features:** seleção por correlação, Kruskal-Wallis, ROC-AUC univariado, PCA e LDA.
- **Classificadores:** Minimum Distance, Fisher LDA, Bayes não-Naive, kNN, SVM (linear e RBF), AdaBoost, Random Forest e Decision Tree.
- **Métricas:** accuracy, precision, recall/sensitivity, specificity, F1 e ROC-AUC (One-vs-Rest), com múltiplas repetições de splits.

---

## Estrutura do repositório

A organização está dividida entre os **dados**, o **código fonte**, os **scripts executáveis** e os **resultados**.

```text
diabetes-risk-ml/
│
├── README.md                  # Documentação do projeto
├── requirements.txt           # Dependências Python
├── config.py                  # Constantes globais: paths, seeds, cenários, modelos e grids
│
├── scripts/                   # Executáveis (orquestram o fluxo por fases)
│   ├── 01_eda.py
│   ├── 02a_make_splits.py
│   ├── 02b_feature_analysis.py
│   ├── 03_experiments.py
│   └── 04_aggregate.py
│
├── utils/                     # Módulos de apoio e testes estatísticos
│   ├── data.py                # Carregar, limpar e guardar dados
│   ├── splits.py              # Criar e ler splits estratificados
│   ├── features.py            # Preprocessadores (scaler, filtros, PCA, LDA)
│   ├── models.py              # Construtores de modelos e Minimum Distance custom
│   ├── statistical_tests.py   # Testes estatísticos e respetivas figuras
│   └── metrics.py             # Cálculo de métricas multiclasse (F1, ROC-AUC, etc.)
│
├── data/                      # DADOS
│   ├── raw/                   # Dataset original (não editar)
│   ├── processed/             # clean.csv (gerado pelo 01_eda)
│   └── splits/                # split_000.npz, split_001.npz... (gerado pelo 02a_make_splits)
│
├── results/                   # RESULTADOS NUMÉRICOS
│   ├── metrics.csv            # Tabela com todas as métricas por (split, cenário, modelo)
│   ├── metrics_summary.csv    # Médias, medianas, desvios-padrão e IQR
│   ├── predictions/           # Previsões guardadas por experiência (.npz)
│   └── statistics/            # Resultados dos testes estatísticos
│
└── figs/                      # FIGURAS PARA O RELATÓRIO
    ├── 1eda/                   # Histogramas, matriz de correlação, distribuição do target
    ├── 2features/              # Variância explicada do PCA, LDA, features selecionadas
    ├── models/                # Boxplots, heatmaps, matrizes de confusão, curvas ROC
    └── errors/                # Matriz de confusão e curvas ROC do melhor modelo
```

---

## Separação `scripts/` vs `utils/`

Para manter o código modular, a lógica está estritamente separada em duas pastas:

> **`scripts/`** (Orquestração)
> Ficheiros executáveis que representam cada fase do projeto. Apenas gerem o fluxo de dados, chamam as funções da pasta `utils/` e geram os outputs finais.

> **`utils/`** (Biblioteca)
> Contém a lógica de cálculo do projeto (métricas, preprocessamento, modelos). Estes ficheiros são usados pelos scripts; `statistical_tests.py` também pode ser executado diretamente.

---

## Como executar o projeto

Os comandos são executados sequencialmente para gerar os resultados fase a fase.

### Fase 1: Análise Exploratória e Limpeza
```bash
python -m scripts.01_eda
```
* **O que faz:** Lê os dados originais, imprime estatísticas, gera as primeiras figuras e cria o ficheiro `data/processed/clean.csv`.
* **Resultado:** Ficheiros de imagem em `figs/1eda/`.

### Fase 2: Criação de Splits
```bash
python -m scripts.02a_make_splits
python -m scripts.02b_feature_analysis
```
* **O que faz:** Cria divisões de treino, validação e teste estratificadas, repetidas com sementes (*seeds*) diferentes. Também gera os rankings de features e as projeções PCA/LDA.
* **Resultado:** Ficheiros `.npz` em `data/splits/` e figuras em `figs/2features/`.

### Fase 3: Treino, Tuning e Avaliação
```bash
python -m scripts.03_experiments
```
* **O que faz:** Corre os modelos de machine learning. Recomenda-se a execução em lotes (piloto, tuning e avaliação final).
* **Configuração:** No topo do ficheiro, selecionam-se os lotes a executar:
  ```python
  SPLITS_TO_RUN = [0, 1, 2]
  SCENARIOS_TO_RUN = ["all", "pca"]
  MODELS_TO_RUN = ["knn", "rf"]
  ```
* **Checkpoint:** Os resultados são gravados incrementalmente em `results/metrics.csv`. Experiências já registadas são ignoradas em execuções futuras.

### Fase 4: Agregação e Figuras Finais
```bash
python -m scripts.04_aggregate
```
* **O que faz:** Lê os resultados numéricos, calcula médias, medianas, desvio-padrão e IQR, e gera as figuras comparativas.
* **Resultado:**
  * Resumo agregado em `results/metrics_summary.csv`.
  * Boxplots e heatmaps em `figs/models/`.
  * Matriz de confusão e curvas ROC do melhor modelo em `figs/errors/`.

### Análise Estatística
```bash
python -m utils.statistical_tests
```
* **O que faz:** Calcula normalidade com Shapiro-Wilk, comparações globais com ANOVA, Kruskal-Wallis e Friedman, e comparações emparelhadas com Wilcoxon e correção de Holm.
* **Resultado:** Apresentação dos resultados no terminal e figuras estatísticas em `figs/models/`.

---

## Fluxo de Dados

A comunicação entre os scripts é feita exclusivamente através de ficheiros guardados em disco.

| Script | Lê | Escreve (Output) |
| :--- | :--- | :--- |
| **01_eda** | `data/raw/` | `data/processed/clean.csv` <br> `figs/1eda/` |
| **02a_make_splits** | `data/processed/clean.csv` | `data/splits/*.npz` |
| **02b_feature_analysis** | `data/processed/clean.csv` <br> `data/splits/` | `figs/2features/` |
| **03_experiments** | `data/processed/clean.csv` <br> `data/splits/*.npz` | `results/metrics.csv` <br> `results/predictions/` |
| **04_aggregate** | `results/metrics.csv` <br> `results/predictions/` | `results/metrics_summary.csv` <br> `figs/models/` <br> `figs/errors/` |
| **statistical_tests** | `results/metrics.csv` | Figuras estatísticas em `figs/models/` |

---

## Metodologia

1. **Splits Repetidos:** Divisão dos dados em treino/validação/teste (ex: 60/20/20), repetida com 15 *seeds* diferentes para garantir robustez estatística.
2. **Pipeline Rigoroso:** O pré-processamento (normalização, PCA, seleção de features) é ajustado **apenas nos dados de treino** e aplicado aos restantes. Isto previne *data leakage* e garante a validade dos resultados.
3. **Tuning (Optuna):** Otimização de hiperparâmetros no conjunto de validação através da framework Optuna para selecionar a melhor configuração de cada modelo.
4. **Avaliação Final:** Teste do modelo final no conjunto de teste (não visto durante o treino).
5. **Análise Estatística:** Uso de Shapiro-Wilk para normalidade, ANOVA, Kruskal-Wallis e Friedman para comparações globais, e Wilcoxon com correção de Holm para comparações emparelhadas entre modelos.