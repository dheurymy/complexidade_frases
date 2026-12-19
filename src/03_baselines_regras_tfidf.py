"""Etapa 3a: baselines de regras e TF-IDF no PorSimplesSent (pares).

Usa as partições oficiais (treino/validação/teste), que não compartilham
production_id. Reporta os dois cenários do guia:
  completo   : todos os pares (inclui a classe 'iguais', que é trivial)
  alterados  : só pares com changed == 'S' (rótulos 0 e 2, a parte difícil)

Uso:  python src/03_baselines_regras_tfidf.py
Entrada: data/pares.csv (gerado por 02_preparar_dados.py)
Saída:   results/baselines_regras_tfidf.csv
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score
from sklearn.svm import LinearSVC

DADOS = Path("data/pares.csv")
RESULTADOS = Path("results")
SEMENTES = [0, 1, 2, 3, 4]


# ---------------------------------------------------------------- métricas
def metricas(y, p, cenario):
    # Em 'alterados' só existem os rótulos 0 e 2, mas uma previsão '1' continua
    # sendo um erro. Por isso o F1 usa [0, 2] e o QWK usa sempre [0, 1, 2].
    labels_f1 = [0, 1, 2] if cenario == "completo" else [0, 2]
    return {
        "acuracia": accuracy_score(y, p),
        "f1_macro": f1_score(y, p, labels=labels_f1, average="macro", zero_division=0),
        "qwk": cohen_kappa_score(y, p, labels=[0, 1, 2], weights="quadratic"),
    }


def avaliar(df, pred, nome):
    """Calcula as métricas nos dois cenários para um conjunto de previsões."""
    pred = pd.Series(pred, index=df.index)
    linhas = []
    for cenario, sub in (("completo", df), ("alterados", df[df["changed"] == "S"])):
        linhas.append({"modelo": nome, "cenario": cenario,
                       **metricas(sub["label"], pred[sub.index], cenario)})
    return linhas


# ------------------------------------------------------------------ regras
def identicas(df):
    return (df["sentence1"].str.strip() == df["sentence2"].str.strip()).to_numpy()


def regra_maioria(df):
    return np.ones(len(df), dtype=int)  # sempre 'iguais'


def regra_identica_ou_acaso(df, semente):
    rng = np.random.default_rng(semente)
    pred = rng.choice([0, 2], size=len(df))
    pred[identicas(df)] = 1
    return pred


def regra_identica_e_curta(df):
    """Idênticas => iguais. Senão, a frase com menos palavras é a mais simples."""
    n1 = df["sentence1"].str.split().str.len().to_numpy()
    n2 = df["sentence2"].str.split().str.len().to_numpy()
    pred = np.where(n1 < n2, 0, 2)  # empate de tamanho: chute fixo em 2
    pred[identicas(df)] = 1
    return pred


# ------------------------------------------------------------------ TF-IDF
def tfidf_diferenca(vec, df):
    """Representa o par como tfidf(frase 2) - tfidf(frase 1)."""
    return vec.transform(df["sentence2"]) - vec.transform(df["sentence1"])


def rodar_tfidf(treino, validacao, teste):
    textos = pd.concat([treino["sentence1"], treino["sentence2"]]).drop_duplicates()
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    vec.fit(textos)
    x_tr, x_va, x_te = (tfidf_diferenca(vec, d) for d in (treino, validacao, teste))

    alt_tr = (treino["changed"] == "S").to_numpy()
    y_tr = treino["label"].to_numpy()
    y_va = validacao["label"].to_numpy()

    def com_porta(d, modelo, x):
        """Porta de identidade: frases idênticas => 'iguais'; o resto vai ao modelo."""
        return np.where(identicas(d), 1, modelo.predict(x))

    resultados = []
    modelos = {
        "TF-IDF + Regressão Logística": lambda c: LogisticRegression(C=c, max_iter=2000),
        "TF-IDF + SVM linear": lambda c: LinearSVC(C=c, max_iter=5000),
    }
    for nome, fabrica in modelos.items():
        # (a) ponta a ponta, 3 classes
        melhor = None
        for c in (0.1, 1, 10, 100):
            modelo = fabrica(c).fit(x_tr, y_tr)
            f1_val = f1_score(y_va, modelo.predict(x_va), average="macro", zero_division=0)
            if melhor is None or f1_val > melhor[0]:
                melhor = (f1_val, c, modelo)
        f1_val, c, modelo = melhor
        print(f"{nome} (3 classes): melhor C = {c} (F1 macro validação = {f1_val:.3f})")
        resultados += avaliar(teste, modelo.predict(x_te), f"{nome} (3 classes, C={c})")

        # (b) porta de identidade + classificador de direção (0 ou 2) treinado só em pares alterados
        melhor = None
        for c in (0.1, 1, 10, 100):
            modelo = fabrica(c).fit(x_tr[alt_tr], y_tr[alt_tr])
            f1_val = f1_score(y_va, com_porta(validacao, modelo, x_va),
                              average="macro", zero_division=0)
            if melhor is None or f1_val > melhor[0]:
                melhor = (f1_val, c, modelo)
        f1_val, c, modelo = melhor
        print(f"{nome} (porta + direção): melhor C = {c} (F1 macro validação = {f1_val:.3f})")
        resultados += avaliar(teste, com_porta(teste, modelo, x_te),
                              f"{nome} (porta de identidade + direção, C={c})")
    return resultados


# -------------------------------------------------------------------- main
def main():
    df = pd.read_csv(DADOS)
    for col in ("sentence1", "sentence2"):
        df[col] = df[col].fillna("").astype(str)
    treino = df[df["particao"] == "train"]
    validacao = df[df["particao"] == "validation"]
    teste = df[df["particao"] == "test"]
    print(f"treino={len(treino)} validação={len(validacao)} teste={len(teste)}")

    # Diagnóstico: o mesmo par de frases em partições diferentes?
    def chaves(d):
        return set(zip(d["sentence1"].str.strip(), d["sentence2"].str.strip()))
    print("Pares do teste que também estão no treino:", len(chaves(teste) & chaves(treino)))
    print("Pares da validação que também estão no treino:",
          len(chaves(validacao) & chaves(treino)))
    print()

    resultados = []
    resultados += avaliar(teste, regra_maioria(teste), "Regra: sempre 'iguais'")

    acaso = []
    for s in SEMENTES:
        acaso += avaliar(teste, regra_identica_ou_acaso(teste, s), "x")
    media = pd.DataFrame(acaso).groupby("cenario")[["acuracia", "f1_macro", "qwk"]].mean()
    for cenario, linha in media.iterrows():
        resultados.append({"modelo": "Regra: idênticas=iguais, resto ao acaso (média de 5)",
                           "cenario": cenario, **linha.to_dict()})

    resultados += avaliar(teste, regra_identica_e_curta(teste),
                          "Regra: idênticas=iguais, resto = frase mais curta é mais simples")
    resultados += rodar_tfidf(treino, validacao, teste)

    tabela = pd.DataFrame(resultados)
    tabela = tabela.sort_values(["cenario", "f1_macro"], ascending=[True, False])
    print("\n" + tabela.round(3).to_string(index=False))

    RESULTADOS.mkdir(exist_ok=True)
    tabela.to_csv(RESULTADOS / "baselines_regras_tfidf.csv", index=False)
    print(f"\nSalvo em {RESULTADOS / 'baselines_regras_tfidf.csv'}")


if __name__ == "__main__":
    main()
