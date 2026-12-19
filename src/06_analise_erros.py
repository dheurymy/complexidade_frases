"""Etapa 6: análise de erros a partir das previsões salvas no teste.

Responde, com as 5 sementes de cada configuração (pares alterados do teste):
  1. Há viés de ordem? (o modelo favorece a frase 1 ou a frase 2?)
  2. O modelo é consistente quando a ordem das frases é trocada? (só se o corpus tiver
     pares invertidos no teste; o script avisa quando não tiver)
  3. A acurácia muda conforme o tipo de par (ORI->NAT, ORI->STR, NAT->STR)?
  4. A acurácia muda conforme a diferença de tamanho entre as frases?

Uso:  python src/06_analise_erros.py
Entradas: data/pares.csv, results/preds/<nome>_s<semente>.csv
Saída:    impressa na tela (copie as tabelas que forem para o artigo)
"""

from pathlib import Path

import numpy as np
import pandas as pd

DADOS = Path("data/pares.csv")
PREDS = Path("results/preds")
SEMENTES = range(5)


def carregar(nome):
    arqs = [PREDS / f"{nome}_s{s}.csv" for s in SEMENTES]
    return [pd.read_csv(a).set_index("indice") for a in arqs if a.exists()]


def media_sementes(nome, funcao):
    return np.mean([funcao(p) for p in carregar(nome)])


def main():
    df = pd.read_csv(DADOS)
    for c in ("sentence1", "sentence2"):
        df[c] = df[c].fillna("").astype(str)
    alt = df[(df["particao"] == "test") & (df["changed"] == "S")]
    verd2 = (alt["label"] == 2).mean() * 100
    print(f"Pares alterados no teste: {len(alt)} ({alt['production_id'].nunique()} textos); "
          f"verdade 'frase 2 mais simples' = {verd2:.1f}%")

    print(f"\n== 1. Viés de ordem (verdade: {verd2:.1f}% de rótulo 2)")
    for nome in ["A", "B", "mbert_A", "C", "C_aug", "C_tta", "mbert_C"]:
        if not carregar(nome):
            continue
        p2 = media_sementes(nome, lambda p: (p.loc[alt.index, "pred"] == 2).mean()) * 100
        e0 = media_sementes(nome, lambda p: (p.loc[alt.index][alt["label"] == 0]["pred"] != 0).mean()) * 100
        e2 = media_sementes(nome, lambda p: (p.loc[alt.index][alt["label"] == 2]["pred"] != 2).mean()) * 100
        print(f"{nome:8s} prevê '2' em {p2:5.1f}% | erro se verdade=0: {e0:4.1f}% | erro se verdade=2: {e2:4.1f}%")

    print("\n== 2. Consistência entre ordens (pares cujo inverso também está no teste)")
    chave = {(r.sentence1.strip(), r.sentence2.strip()): i for i, r in alt.iterrows()}
    inv = [(i, chave[(r.sentence2.strip(), r.sentence1.strip())]) for i, r in alt.iterrows()
           if (r.sentence2.strip(), r.sentence1.strip()) in chave
           and r.sentence1.strip() != r.sentence2.strip()]
    print(f"Pares com inverso no teste: {len(inv)}")
    if inv:
        for nome in ["A", "C", "C_tta"]:
            if carregar(nome):
                inc = media_sementes(nome, lambda p: np.mean(
                    [(p.loc[a, "pred"] + p.loc[b, "pred"]) != 2 for a, b in inv])) * 100
                print(f"{nome:6s} inconsistente: {inc:.1f}%")
    else:
        print("Nenhum: o corpus traz cada par em uma só ordem. O aumento de dados acrescenta "
              "ordens que o corpus não tem.")

    print("\n== 3. Acurácia (%) por tipo de par")
    linhas = []
    for nome in ["A", "C", "mbert_A", "mbert_C"]:
        if not carregar(nome):
            continue
        linha = {"config": nome}
        for nivel, g in alt.groupby("level"):
            linha[f"{nivel} (n={len(g)})"] = media_sementes(
                nome, lambda p: (p.loc[g.index, "pred"] == g["label"]).mean()) * 100
        linhas.append(linha)
    print(pd.DataFrame(linhas).round(1).to_string(index=False))

    print("\n== 4. Acurácia (%) por diferença de tamanho (em palavras) entre as frases")
    d = (alt["sentence2"].str.split().str.len() - alt["sentence1"].str.split().str.len()).abs()
    faixas = pd.cut(d, [-1, 0, 1, 3, 6, 100], labels=["0", "1", "2-3", "4-6", "7+"])
    linhas = []
    for nome in ["A", "C"]:
        if not carregar(nome):
            continue
        linha = {"config": nome}
        for faixa, g in alt.groupby(faixas, observed=True):
            linha[f"dif={faixa} (n={len(g)})"] = media_sementes(
                nome, lambda p: (p.loc[g.index, "pred"] == g["label"]).mean()) * 100
        linhas.append(linha)
    print(pd.DataFrame(linhas).round(1).to_string(index=False))


if __name__ == "__main__":
    main()
