# Comparação de complexidade de frases em português (PorSimplesSent)

Código e resultados do artigo **"Consistência por Troca de Ordem na Comparação de Complexidade de Frases em Português com BERTimbau"**.

**Tarefa:** dado um par de frases do corpus PorSimplesSent, decidir qual é a mais simples (ou se são iguais). Frases idênticas são resolvidas por uma porta de identidade; um classificador decide a direção nos demais pares.

**Ideia central:** a tarefa é antissimétrica (trocar a ordem das frases inverte o rótulo). Treinamos um *cross-encoder* BERT com as duas ordens (aumento de dados) e/ou fazemos a média das previsões das duas ordens no teste (TTA).

## Resultado principal

Acurácia no teste, apenas pares alterados (média de 5 sementes para os modelos neurais):

| Modelo | Acurácia (%) |
|---|---|
| Regra: frase mais curta | 75,2 |
| Word2Vec (NILC) + regressão logística | 70,1 |
| TF-IDF + regressão logística | 80,3 |
| BERTimbau | 89,0 ± 0,8 |
| BERTimbau + antissimetria (aumento + TTA) | 94,1 ± 0,8 |
| BERT multilíngue | 88,6 ± 1,5 |
| BERT multilíngue + antissimetria | 92,6 ± 0,8 |

A tabela completa, com F1 macro e QWK, está em `results/tabela_agregada.csv`. As comparações com intervalo de confiança (bootstrap por texto de origem) estão em `results/comparacoes_bootstrap.csv`.

## Estrutura

```
src/
├── 01_inspecionar_dataset.py      inspeciona o dataset do Hugging Face
├── 02_preparar_dados.py           gera data/pares.csv
├── 03_baselines_regras_tfidf.py   regras e TF-IDF
├── 03b_baseline_word2vec.py       Word2Vec (embeddings do NILC)
├── 04_bertimbau_pares.py          cross-encoder BERT (precisa de GPU; usamos o Google Colab)
├── 05_agregar_resultados.py       média e desvio, tabela LaTeX e bootstrap
└── 06_analise_erros.py            viés de ordem, tipo de par e diferença de tamanho
results/
├── bertimbau_resultados.csv       uma linha por cenário e execução (10 configurações x 5 sementes)
├── baselines_regras_tfidf.csv
├── baselines_word2vec.csv
├── tabela_agregada.csv, tabela_resultados.tex, comparacoes_bootstrap.csv
└── preds/                         previsões no teste de cada execução
```

A pasta `data/` não está no repositório: o dataset é baixado do Hugging Face pelo script 02 (`ruanchaves/porsimplessent`).

## Como reproduzir

### 1. Instalação

Python 3.10 a 3.12 é o mais seguro (testamos o 3.14 no Windows para os scripts que não usam GPU).

```
python -m venv .venv
.venv\Scripts\activate          # Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Dados e baselines (no computador, sem GPU)

```
python src/02_preparar_dados.py
python src/03_baselines_regras_tfidf.py
python src/03b_baseline_word2vec.py     # baixa cerca de 1,1 GB de embeddings na primeira vez
```

O script 01 é opcional (só imprime a estrutura do dataset).

### 3. BERT (GPU, por exemplo no Google Colab)

Suba para o Colab a pasta `src/` e o arquivo `data/pares.csv` (gerado no passo 2). Num ambiente com GPU:

```
pip install -q transformers scikit-learn pandas
```

Cada configuração foi rodada com as sementes 0 a 4, com `--epocas 6 --max_len 192` (os valores padrão do script são outros, por isso passamos explicitamente). Exemplo para a configuração A, semente 0:

```
python src/04_bertimbau_pares.py --nome A --semente 0 --epocas 6 --max_len 192
```

Argumentos de cada configuração (some a eles `--semente S --epocas 6 --max_len 192`):

| Nome | Argumentos |
|---|---|
| A | `--nome A` |
| B | `--nome B --atributos simples` |
| C | `--nome C --antissimetria ambos` |
| C_aug | `--nome C_aug --antissimetria aumento` |
| C_tta | `--nome C_tta --antissimetria tta` |
| D | `--nome D --atributos simples --antissimetria ambos` |
| P3_ce | `--nome P3_ce --tarefa tres_classes --perda ce` |
| P3_ord | `--nome P3_ord --tarefa tres_classes --perda ordinal` |
| mbert_A | `--nome mbert_A --modelo bert-base-multilingual-cased` |
| mbert_C | `--nome mbert_C --modelo bert-base-multilingual-cased --antissimetria ambos` |

O script acrescenta uma linha por cenário em `results/bertimbau_resultados.csv` e salva as previsões em `results/preds/<nome>_s<semente>.csv`. Uma execução leva cerca de 23 s por época (sem aumento) ou 48 s por época (com aumento) numa GPU de Colab. Teste rápido do código: `--limite 64 --epocas 1`.

### 4. Agregação e análise

Com `results/bertimbau_resultados.csv` e `results/preds/` no computador:

```
python src/05_agregar_resultados.py
python src/06_analise_erros.py
```

## Observações

- `datasets` precisa ficar abaixo da versão 4 para carregar o PorSimplesSent (o dataset usa um script de carregamento).
- Três frases do dataset aparecem vazias ao ler o CSV; os scripts as tratam como texto vazio.
- Modelos usados: `neuralmind/bert-base-portuguese-cased` (BERTimbau Base), `bert-base-multilingual-cased` e os embeddings `nilc-nlp/word2vec-cbow-300d`, todos no Hugging Face.


