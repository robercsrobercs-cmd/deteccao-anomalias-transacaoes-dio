# Detecção de Fraude em Cartão de Crédito 

Este projeto desenvolve e compara modelos de Machine Learning para identificar transações fraudulentas de cartão de crédito, utilizando uma base de dados real e altamente desbalanceada (apenas 0,17% das transações são fraudes).

## 1. Por que a Acurácia Engana?
Com apenas 0,17% de fraudes, um modelo ingênuo que classifique todas as transações como normais teria uma acurácia de **99,83%**, mas deixaria passar 100% das fraudes. Por isso, avaliamos os modelos utilizando:
- **Recall (Sensibilidade):** Capacidade de detectar fraudes reais.
- **Precisão:** Proporção de acertos entre os alertas de fraude emitidos.
- **F1-Score:** Média harmônica entre Precisão e Recall.

## 2. Preparação dos Dados
- **Amount_log:** Aplicamos transformação logarítmica (`np.log1p`) nos valores de transação para mitigar o impacto de outliers gigantes.
- **Escalonamento:** Padronizamos as features usando `StandardScaler` de forma segura dentro de um `Pipeline`.
- **Divisão Estratificada:** Usamos `stratify=y` na divisão de treino/teste para assegurar a exata proporção de 0,17% de fraudes em ambos os conjuntos.

## 3. Comparação de Modelos (Limiar 0.5)
1. **Regressão Logística (Baseline):** Recall altíssimo (92%), mas Precisão irrisória (6%), gerando falsos positivos demais.
2. **Random Forest:** Excelente Precisão (96%), mas com Recall moderado (74%).
3. **XGBoost:** Excelente equilíbrio natural com Recall de 83% e Precisão de 87%.

## 4. Otimização de Hiperparâmetros e Limiar de Decisão
- Rodamos uma busca com `GridSearchCV` focado em otimizar o **Recall** do Random Forest.
- Ajustamos o limiar de decisão de **0.5 para 0.3**. Com isso, elevamos o Recall do melhor estimador de **83% para 89%**.
- *Justificativa de negócio:* Reduzir o limiar de 0.5 para 0.3 aumenta levemente os falsos alarmes, mas garante que pegamos **89% de todas as fraudes**, o que minimiza muito o prejuízo financeiro direto.

## 5. Explicabilidade (SHAP)
A análise global com o SHAP demonstrou que as features **V14**, **V4** e **V12** são as mais críticas para a decisão do modelo. Valores muito baixos de V14 e V12 indicam forte propensão a fraude.
