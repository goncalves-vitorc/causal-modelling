# Causal Modelling — Risco de Crédito (Lending Club)

Projeto didático de **Inferência Causal e Causal Machine Learning** aplicado a risco de crédito, utilizando dados do **Lending Club** (`accepted_2007_to_2018Q4`).

## Objetivo
Ir além da modelagem preditiva tradicional (*Behaviour Score*, $P(Y \mid X)$) para responder perguntas intervencionais ($P(Y \mid do(T))$):
> *Qual o efeito causal de conceder um prazo de pagamento maior (`60 meses` vs. `36 meses`) sobre a probabilidade de default, e como esse efeito varia entre diferentes perfis de clientes (CATE)?*

## Roteiro do Projeto
1. **Setup e Ambiente** (`step-01-setup`)
2. **Ingestão Leve, Filtros e EDA Causal** (`step-02-eda-and-sample`)
3. **Formulação da DAG e Diagnóstico de Overlap** (`step-03-dag-and-overlap`)
4. **Baseline Preditivo (SHAP) vs. ATE via Double Machine Learning** (`step-04-dml-ate`)
5. **Efeitos Heterogêneos (CATE) com Causal Forest** (`step-05-causal-forest-cate`)
6. **Testes de Refutação e Análise de Sensibilidade** (`step-06-refutation`)
7. **Guia Visual e Execução em Escala (Kaggle)** (`step-07-docs-and-kaggle`)
