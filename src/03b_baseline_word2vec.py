"""Etapa 3b: baseline com Word2Vec (embeddings estáticos do NILC) no PorSimplesSent.

Ideia: cada frase vira a média dos vetores das suas palavras. O par vira a
diferença  vetor(frase 2) - vetor(frase 1)  e um classificador simples decide a
direção. Frases idênticas vão direto para 'iguais' (porta de identidade),
como nos outros modelos.

Embeddings: NILC, Word2Vec CBOW 300d (Hartmann et al., 2017), baixados do
Hugging Face (repositório nilc-nlp/word2vec-cbow-300d, cerca de 1,1 GB).
O download é automático na primeira execução (fica no cache do Hugging Face).

Uso:  python src/03b_baseline_word2vec.py
Entrada: data/pares.csv
Saída:   results/baselines_word2vec.csv
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download
from safetensors.numpy import load_file
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

REPO = "nilc-nlp/word2vec-cbow-300d"
DADOS = Path("data/pares.csv")
RESULTADOS = Path("results")
PADRAO_PALAVRA = re.compile(r"\w+", re.UNICODE)


# ---------------------------------------------------------------- métricas
def metricas(y, p, cenario):
    labels_f1 = [0, 1, 2] if cenario == "completo" else [0, 2]
    return {
        "acuracia": accuracy_score(y, p),
        "f1_macro": f1_score(y, p, labels=labels_f1, average="macro", zero_division=0),
        "qwk": cohen_kappa_score(y, p, labels=[0, 1, 2], weights="quadratic"),
    }


def avaliar(df, pred, nome):
    pred = pd.Series(pred, index=df.index)
    linhas = []
    for cenario, sub in (("completo", df), ("alterados", df[df["changed"] == "S"])):
        linhas.append({"modelo": nome, "cenario": cenario,
                       **metricas(sub["label"], pred[sub.index], cenario)})
    return linhas


# -------------------------------------------------------------- embeddings
def tokens(frase):
    return PADRAO_PALAVRA.findall(frase.lower())


def carregar_embeddings(palavras_do_corpus):
    """Baixa o modelo e mantém só os vetores das palavras que aparecem no corpus."""
    arq_vetores = hf_hub_download(REPO, "embeddings.safetensors")
    arq_vocab = hf_hub_download(REPO, "vocab.txt")
    vetores = load_file(arq_vetores)["embeddings"]
    with open(arq_vocab, encoding="utf-8") as f:
        vocab = [linha.rstrip("\n") for linha in f]
    assert len(vocab) == vetores.shape[0], "vocabulário e matriz com tamanhos diferentes"
    indice = {}
    for i, p in enumerate(vocab):
        if p in palavras_do_corpus and p not in indice:
            indice[p] = i
    print(f"Embeddings: {vetores.shape[0]} palavras x {vetores.shape[1]} dimensões; "
          f"{len(indice)} das {len(palavras_do_corpus)} palavras do corpus existem no modelo")
    return {p: vetores[i].astype(np.float32) for p, i in indice.items()}, vetores.shape[1]


def vetor_frase(frase, emb, dim):
    vs = [emb[t] for t in tokens(frase) if t in emb]
    return np.mean(vs, axis=0) if vs else np.zeros(dim, dtype=np.float32)


def vetor_par(df, emb, dim):
    v1 = np.stack([vetor_frase(s, emb, dim) for s in df["sentence1"]])
    v2 = np.stack([vetor_frase(s, emb, dim) for s in df["sentence2"]])
    return v2 - v1


def identicas(df):
    return (df["sentence1"].str.strip() == df["sentence2"].str.strip()).to_numpy()


# -------------------------------------------------------------------- main
def main():
    df = pd.read_csv(DADOS)
    for col in ("sentence1", "sentence2"):
        df[col] = df[col].fillna("").astype(str)
    treino = df[df["particao"] == "train"]
    validacao = df[df["particao"] == "validation"]
    teste = df[df["particao"] == "test"]

    palavras = set()
    for col in ("sentence1", "sentence2"):
        for s in df[col]:
            palavras.update(tokens(s))
    emb, dim = carregar_embeddings(palavras)

    x_tr, x_va, x_te = (vetor_par(d, emb, dim) for d in (treino, validacao, teste))
    escala = StandardScaler().fit(x_tr)
    x_tr, x_va, x_te = (escala.transform(x) for x in (x_tr, x_va, x_te))

    alt_tr = (treino["changed"] == "S").to_numpy()
    y_tr = treino["label"].to_numpy()
    y_va = validacao["label"].to_numpy()

    def com_porta(d, modelo, x):
        return np.where(identicas(d), 1, modelo.predict(x))

    resultados = []
    modelos = {
        "Word2Vec + Regressão Logística": lambda c: LogisticRegression(C=c, max_iter=3000),
        "Word2Vec + SVM linear": lambda c: LinearSVC(C=c, max_iter=10000),
    }
    for nome, fabrica in modelos.items():
        melhor = None
        for c in (0.00001, 0.0001, 0.001, 0.01, 0.1, 1, 10):
            modelo = fabrica(c).fit(x_tr[alt_tr], y_tr[alt_tr])
            f1_val = f1_score(y_va, com_porta(validacao, modelo, x_va),
                              average="macro", zero_division=0)
            if melhor is None or f1_val > melhor[0]:
                melhor = (f1_val, c, modelo)
        f1_val, c, modelo = melhor
        print(f"{nome} (porta + direção): melhor C = {c} (F1 macro validação = {f1_val:.3f})")
        resultados += avaliar(teste, com_porta(teste, modelo, x_te),
                              f"{nome} (porta de identidade + direção, C={c})")

    tabela = pd.DataFrame(resultados).sort_values(["cenario", "f1_macro"],
                                                  ascending=[True, False])
    print("\n" + tabela.round(3).to_string(index=False))
    RESULTADOS.mkdir(exist_ok=True)
    tabela.to_csv(RESULTADOS / "baselines_word2vec.csv", index=False)
    print(f"\nSalvo em {RESULTADOS / 'baselines_word2vec.csv'}")


if __name__ == "__main__":
    main()
