"""Etapa 5: agrega os resultados das várias sementes e compara as configurações.

Gera:
  results/tabela_agregada.csv        média e desvio padrão por configuração e cenário
  results/tabela_resultados.tex      tabela pronta para o artigo (pares alterados)
  results/comparacoes_bootstrap.csv  diferenças entre configurações, com IC 95% e p-valor

A comparação usa bootstrap pelos TEXTOS DE ORIGEM (production_id): os pares de um mesmo
texto são correlacionados, então reamostramos textos inteiros, não pares soltos. Para cada
par de frases usamos a fração de sementes que acertou, de modo que a variação entre
sementes já está dentro da média e o bootstrap mede a variação entre textos.

Uso:  python src/05_agregar_resultados.py
Entradas: results/bertimbau_resultados.csv, results/preds/*.csv, data/pares.csv
          (opcional) results/baselines_regras_tfidf.csv
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd

RESULTADOS = Path("results")
DADOS = Path("data/pares.csv")
N_BOOT = 10000

ORDEM = ["A", "B", "C", "D", "C_aug", "C_tta", "P3_ce", "P3_ord", "mbert_A", "mbert_C"]
ROTULOS = {
    "A": "BERTimbau",
    "B": "BERTimbau + atributos",
    "C": "BERTimbau + antissimetria (aumento + TTA)",
    "D": "BERTimbau + atributos + antissimetria",
    "C_aug": "BERTimbau + antissimetria (só aumento)",
    "C_tta": "BERTimbau + antissimetria (só TTA)",
    "P3_ce": "BERTimbau, 3 classes (entropia cruzada)",
    "P3_ord": "BERTimbau, 3 classes (perda ordinal)",
    "mbert_A": "BERT multilíngue",
    "mbert_C": "BERT multilíngue + antissimetria",
}
COMPARACOES = [
    ("C", "A", "antissimetria (aumento + TTA) sobre o BERTimbau puro"),
    ("C_aug", "A", "só o aumento sobre o BERTimbau puro"),
    ("C_tta", "A", "só o TTA sobre o BERTimbau puro"),
    ("C", "C_aug", "TTA além do aumento"),
    ("C", "C_tta", "aumento além do TTA"),
    ("B", "A", "atributos sobre o BERTimbau puro"),
    ("D", "C", "atributos sobre a antissimetria"),
    ("P3_ord", "P3_ce", "perda ordinal sobre entropia cruzada (3 classes)"),
    ("mbert_A", "A", "BERT multilíngue contra BERTimbau"),
    ("mbert_C", "C", "BERT multilíngue contra BERTimbau, com antissimetria"),
    ("mbert_C", "mbert_A", "antissimetria no BERT multilíngue"),
]


# ------------------------------------------------------------------ agregação
def agregar(df, cenario):
    d = df[df["cenario"] == cenario]
    g = d.groupby("nome")[["acuracia", "f1_macro", "qwk"]]
    media, desvio = g.mean(), g.std(ddof=1).fillna(0.0)
    saida = media.add_suffix("_media").join(desvio.add_suffix("_dp"))
    saida["n_sementes"] = d.groupby("nome")["semente"].nunique()
    saida = saida.reindex([n for n in ORDEM if n in saida.index] +
                          [n for n in saida.index if n not in ORDEM])
    saida.insert(0, "cenario", cenario)
    return saida


def fmt(m, s, pct=True, casas=1):
    fator = 100 if pct else 1
    return f"{m * fator:.{casas}f} ± {s * fator:.{casas}f}"


def mostrar(tab, titulo):
    print(f"\n{titulo}")
    linhas = []
    for nome, r in tab.iterrows():
        linhas.append({"config": nome, "n": int(r["n_sementes"]),
                       "acurácia %": fmt(r["acuracia_media"], r["acuracia_dp"]),
                       "F1 macro %": fmt(r["f1_macro_media"], r["f1_macro_dp"]),
                       "QWK": fmt(r["qwk_media"], r["qwk_dp"], pct=False, casas=3)})
    print(pd.DataFrame(linhas).to_string(index=False))


def virgula(s):
    return s.replace(".", ",")


def baselines_para_tabela():
    arqs = [RESULTADOS / n for n in ("baselines_regras_tfidf.csv", "baselines_word2vec.csv")]
    arqs = [a for a in arqs if a.exists()]
    if not arqs:
        return []
    b = pd.concat([pd.read_csv(a) for a in arqs], ignore_index=True)
    b = b[b["cenario"] == "alterados"]
    mantem = b[b["modelo"].str.contains("porta de identidade") |
               b["modelo"].str.startswith("Regra: idênticas=iguais, resto = frase")]
    nomes = {"Regra: idênticas=iguais, resto = frase mais curta é mais simples":
             "Regra: a frase mais curta é a mais simples"}
    return [(nomes.get(r["modelo"], r["modelo"]), r) for _, r in mantem.iterrows()]


def gerar_tex(tab):
    n_max = int(tab["n_sementes"].max())
    linhas = [
        r"\begin{table}[ht]", r"\centering",
        r"\caption{Resultados no teste, apenas pares alterados "
        rf"(média $\pm$ desvio padrão em até {n_max} sementes; baselines com execução única).}}",
        r"\label{tab:resultados}", r"\begin{tabular}{lccc}", r"\toprule",
        r"Modelo & Acurácia (\%) & F1 macro (\%) & QWK \\", r"\midrule",
    ]
    for nome, r in baselines_para_tabela():
        linhas.append(f"{nome.replace('%', chr(92) + '%')} & {virgula(f'{r.acuracia * 100:.1f}')} & "
                      f"{virgula(f'{r.f1_macro * 100:.1f}')} & {virgula(f'{r.qwk:.3f}')} \\\\")
    linhas.append(r"\midrule")
    for nome, r in tab.iterrows():
        rotulo = ROTULOS.get(nome, nome)
        linhas.append(f"{rotulo} & {virgula(fmt(r.acuracia_media, r.acuracia_dp))} & "
                      f"{virgula(fmt(r.f1_macro_media, r.f1_macro_dp))} & "
                      f"{virgula(fmt(r.qwk_media, r.qwk_dp, pct=False, casas=3))} \\\\")
    linhas += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(linhas).replace("±", r"$\pm$")


# ------------------------------------------------------------------ bootstrap
def acertos_por_par(nome, pares):
    """Fração de sementes que acertou cada par do teste (índice = índice em pares.csv)."""
    colunas = []
    for arq in sorted((RESULTADOS / "preds").glob(f"{nome}_s*.csv")):
        if not re.fullmatch(rf"{re.escape(nome)}_s\d+\.csv", arq.name):
            continue
        p = pd.read_csv(arq).set_index("indice")
        colunas.append((p["pred"] == p["label"]).astype(float))
    if not colunas:
        return None
    return pd.concat(colunas, axis=1).mean(axis=1)


def bootstrap(score_x, score_y, grupos, rng):
    d = (score_x - score_y).to_numpy()
    g = grupos.loc[score_x.index].to_numpy()
    ids, inv = np.unique(g, return_inverse=True)
    somas = np.bincount(inv, weights=d, minlength=len(ids))
    cont = np.bincount(inv, minlength=len(ids)).astype(float)
    idx = rng.integers(0, len(ids), size=(N_BOOT, len(ids)))
    difs = somas[idx].sum(axis=1) / cont[idx].sum(axis=1)
    p = 2 * min((difs <= 0).mean(), (difs >= 0).mean())
    return d.mean(), np.percentile(difs, 2.5), np.percentile(difs, 97.5), max(p, 1 / N_BOOT)


def comparar(cenario, pares):
    rng = np.random.default_rng(0)
    linhas = []
    for x, y, descricao in COMPARACOES:
        sx, sy = acertos_por_par(x, pares), acertos_por_par(y, pares)
        if sx is None or sy is None:
            continue
        comum = sx.index.intersection(sy.index)
        if cenario == "alterados":
            comum = comum[(pares.loc[comum, "changed"] == "S").to_numpy()]
        dif, lo, hi, p = bootstrap(sx.loc[comum], sy.loc[comum], pares["production_id"], rng)
        linhas.append({"cenario": cenario, "comparacao": f"{x} - {y}", "descricao": descricao,
                       "dif_acuracia_pp": 100 * dif, "ic95_inf_pp": 100 * lo,
                       "ic95_sup_pp": 100 * hi, "p_valor": p,
                       "textos_de_origem": pares.loc[comum, "production_id"].nunique()})
    return pd.DataFrame(linhas)


# ----------------------------------------------------------------------- main
def main():
    arq = RESULTADOS / "bertimbau_resultados.csv"
    if not arq.exists():
        raise SystemExit(f"Não achei {arq}. Rode primeiro o 04_bertimbau_pares.py.")
    df = pd.read_csv(arq)
    print(f"{len(df) // 2} execuções lidas, {df['nome'].nunique()} configurações.")

    tabelas = [agregar(df, c) for c in ("alterados", "completo")]
    tab_agregada = pd.concat(tabelas)
    tab_agregada.to_csv(RESULTADOS / "tabela_agregada.csv")
    mostrar(tabelas[0], "PARES ALTERADOS (cenário principal)")
    mostrar(tabelas[1], "CONJUNTO COMPLETO")

    (RESULTADOS / "tabela_resultados.tex").write_text(gerar_tex(tabelas[0]), encoding="utf-8")
    print("\nTabela LaTeX salva em results/tabela_resultados.tex")

    if (RESULTADOS / "preds").exists() and DADOS.exists():
        pares = pd.read_csv(DADOS)
        comp = pd.concat([comparar(c, pares) for c in ("alterados", "completo")])
        if len(comp):
            comp.to_csv(RESULTADOS / "comparacoes_bootstrap.csv", index=False)
            print("\nCOMPARAÇÕES (bootstrap por texto de origem; diferença em pontos percentuais)")
            vis = comp[comp["cenario"] == "alterados"][
                ["comparacao", "dif_acuracia_pp", "ic95_inf_pp", "ic95_sup_pp", "p_valor"]]
            print(vis.round(4).to_string(index=False))
            print("\nLeitura: se o intervalo de 95% não inclui zero, a diferença é confiável. "
                  "Com muitas comparações, desconfie de p-valores pouco abaixo de 0,05.")
            print("Salvo em results/comparacoes_bootstrap.csv (inclui o cenário completo).")


if __name__ == "__main__":
    main()
