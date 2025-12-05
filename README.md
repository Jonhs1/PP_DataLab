# Projeto Prático -- Análise de Dados e Machine Learning

Este repositório contém a implementação completa do Projeto Prático
(PP), estruturado para uso no Visual Studio / VS Code. Ele integra ETL,
análise exploratória, modelagem e avaliação de algoritmos de machine
learning utilizando Python.

## 📁 Estrutura do Projeto

    PP_analisededados/
    │
    ├── data/
    │   └── sample_dataset.csv
    │
    ├── models/
    |
    ├── notebooks/
    │   ├── 01_EDA_skeleton.py
    │   └── 02_Modeling_skeleton.py
    |
    ├── src/
    │   ├── etl.py
    │   └── train.py
    │
    ├── venv/
    │
    ├── README.md
    ├── requirements.txt
    └── run_all.sh

------------------------------------------------------------------------

## 🎯 Objetivo do Projeto

Demonstrar a aplicação integrada dos conhecimentos da disciplina,
incluindo:

-   ETL (extração, transformação e carga)
-   limpeza e preparação dos dados
-   análise exploratória com visualizações
-   aplicação de algoritmos de machine learning
-   avaliação dos resultados
-   documentação clara do processo

------------------------------------------------------------------------

## ⚙️ Como Executar

### 1. Instale as dependências

``` sh
pip install -r requirements.txt
```

### 2. Execute o processo de ETL

``` sh
python src/etl.py
```

### 3. Execute o treinamento dos modelos

``` sh
python src/train.py
```

### 4. (Opcional) Execute tudo de uma vez

``` sh
bash run_all.sh
```

------------------------------------------------------------------------

## 📊 Resultados

Os modelos treinados são salvos em:

    models/

------------------------------------------------------------------------

## 🧩 Sobre os Dados

O projeto utiliza um dataset sintético criado exclusivamente para fins
didáticos. Ele pode ser substituído por qualquer conjunto de dados real
ou fictício.

------------------------------------------------------------------------

## 🏁 Conclusão

Este projeto serve como base sólida para demonstrar:

-   capacidade de resolver problemas com dados
-   organização e modularização de código
-   autonomia no desenvolvimento analítico
-   domínio de machine learning aplicado

## 📜 Autor

Projeto desenvolvido por João Victor Miranda


