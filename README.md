# Previsão de Rotatividade de Clientes — Beta Bank

Neste projeto, construí e avaliei modelos de classificação supervisionada sobre os dados de clientes do **Beta Bank** (`Churn.csv`, com 10.000 registros iniciais) para prever a saída de clientes (`exited`), buscando maximizar o **F1-score** (meta mínima de **0,59** no conjunto de teste) e comparar o resultado com a métrica **AUC-ROC**.

## Preparação e Equilíbrio de Classes

Utilizando **Python**, **Pandas** e **scikit-learn**, realizei a preparação da base e a análise da distribuição da variável alvo:

* **Limpeza e variáveis:** Padronizei os nomes das colunas em minúsculas, comparei a taxa de saída entre registros com `tenure` ausente (~20,1%) e não ausente (~20,4%), removi as linhas com `tenure` nulo (restando 9.091 registros), apliquei codificação binária/one-hot em `gender` e `geography` (`drop_first=True`) e descartei colunas identificadoras (`rownumber`, `customerid`, `surname`).
* **Desequilíbrio e linha de base:** Dividi os dados em treino, validação e teste (`60/20/20`, `random_state=12345`), identificando desequilíbrio aproximado de 4 para 1 entre clientes que permaneceram e os que saíram. Na `LogisticRegression` sem balanceamento, o `F1-score` na validação ficou em cerca de `0,021` (sensibilidade de ~0,011 e precisão de ~0,333).

## Balanceamento e Ajuste de Modelos

Para lidar com o desequilíbrio de classes e melhorar o desempenho preditivo:

* **Abordagens de balanceamento:** Testei `class_weight='balanced'`, `upsampling` (repetindo a classe positiva em 4x) e `downsampling` (fracionando a classe negativa em 0,25) na Regressão Logística, alcançando cerca de `0,493` de `F1-score` na validação com `class_weight='balanced'`, contra ~0,449 no upsampling e ~0,451 no downsampling.
* **Comparação de modelos na validação:** Avaliei `DecisionTreeClassifier` com `class_weight='balanced'` (`max_depth` de 1 a 10, pico de ~0,556 em `max_depth=7`) e `RandomForestClassifier` com `class_weight='balanced'` (`n_estimators` e `max_depth` de 1 a 20), obtendo o melhor `F1-score` na validação com `n_estimators=14` e `max_depth=9` (~0,603).

## Avaliação Final no Conjunto de Teste

Com o modelo final `RandomForestClassifier(random_state=12345, class_weight='balanced', n_estimators=14, max_depth=9)`, avaliei o conjunto de teste e comparei as métricas:

* **Resultados no teste:** Alcancei **F1-score de ~0,595** (acima da meta mínima de 0,59) e **AUC-ROC de ~0,846**.
* **F1-score vs. AUC-ROC:** O `F1-score` avalia o equilíbrio entre precisão e sensibilidade sob um limiar de decisão específico, sendo mais sensível ao desbalanceamento e ao ponto de corte, enquanto o `AUC-ROC` mede a capacidade de ordenação/separação entre as classes em todos os limiares possíveis.

## Ferramentas e Bibliotecas

* **Python**, **Pandas** e **scikit-learn** (`train_test_split`, `LogisticRegression`, `DecisionTreeClassifier`, `RandomForestClassifier`, `shuffle`, `recall_score`, `precision_score`, `f1_score`, `accuracy_score`, `roc_auc_score`).
```
