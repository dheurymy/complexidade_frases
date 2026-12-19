"""Etapa 2: juntar as partições, conferir a estrutura e salvar os dados.

O PorSimplesSent vem como PARES de frases (sentence1, sentence2) com:
  label: 0 = frase 1 mais simples, 1 = igualmente simples, 2 = frase 2 mais simples
  level: ORI->NAT, ORI->STR ou NAT->STR (níveis das frases de origem e destino)
  production_id: identifica o texto de origem (usar como grupo no split)

Este script NÃO assume nada além disso. Ele imprime estatísticas que decidem
como o artigo vai definir a tarefa, e salva:
  data/pares.csv           todos os pares, com a coluna 'particao'
  data/frases_niveis.csv   frases únicas com nível (original/natural/strong)

Uso:  python src/02_preparar_dados.py
"""

from pathlib import Path

import pandas as pd
from datasets import load_dataset

REPO = "ruanchaves/porsimplessent"
SAIDA = Path("data")


def carregar_pares():
    ds = load_dataset(REPO, trust_remote_code=True)
    partes = []
    for nome, split in ds.items():
        df = split.to_pandas()
        # a coluna 'split' do dataset tem outro significado; a nossa é 'particao'
        df["particao"] = nome
        partes.append(df)
    return pd.concat(partes, ignore_index=True)


def frases_com_nivel(df):
    """Cada par traz duas frases com seus níveis. Junta tudo em frases únicas."""
    linhas = []
    for r in df.itertuples(index=False):
        origem, destino = r.level.split("->")
        linhas.append((r.production_id, r.particao, r.sentence_text_from, origem))
        linhas.append((r.production_id, r.particao, r.sentence_text_to, destino))
    f = pd.DataFrame(linhas, columns=["production_id", "particao", "texto", "nivel"])
    f["texto"] = f["texto"].str.strip()
    f = f.drop_duplicates()
    # mesma frase aparecendo com níveis diferentes (frase que não mudou na simplificação)
    n_niveis = f.groupby(["production_id", "texto"])["nivel"].transform("nunique")
    f["ambigua"] = n_niveis > 1
    return f


def titulo(texto):
    print("\n" + "=" * 70)
    print(texto)
    print("=" * 70)


def main():
    SAIDA.mkdir(exist_ok=True)
    df = carregar_pares()

    titulo("1. Tamanho")
    print("Total de pares:", len(df))
    print(df["particao"].value_counts().to_string())
    print("\nTextos de origem (production_id) por partição:")
    print(df.groupby("particao")["production_id"].nunique().to_string())

    titulo("2. Vazamento entre partições")
    ids = {p: set(g["production_id"]) for p, g in df.groupby("particao")}
    nomes = sorted(ids)
    for i, a in enumerate(nomes):
        for b in nomes[i + 1:]:
            print(f"production_id em comum entre {a} e {b}: {len(ids[a] & ids[b])}")

    titulo("3. Rótulos")
    print("label (0=frase 1 mais simples, 1=iguais, 2=frase 2 mais simples):")
    print(df["label"].value_counts().sort_index().to_string())
    print("\nlevel x label:")
    print(pd.crosstab(df["level"], df["label"]).to_string())
    print("\nchanged x label:")
    print(pd.crosstab(df["changed"], df["label"]).to_string())
    print("\ncoluna 'split' (do dataset) x label:")
    print(pd.crosstab(df["split"], df["label"]).to_string())

    titulo("4. O rótulo 'iguais' é trivial?")
    iguais = df["sentence1"].str.strip() == df["sentence2"].str.strip()
    print("Texto idêntico nas duas frases x label:")
    print(pd.crosstab(iguais.rename("frases_identicas"), df["label"]).to_string())
    print("\nPares duplicados (mesmas duas frases):",
          int(df.duplicated(["sentence1", "sentence2"]).sum()))

    titulo("5. Classificação de frases isoladas em 3 níveis")
    frases = frases_com_nivel(df)
    print("Frases únicas (texto, nível):", len(frases))
    print(frases["nivel"].value_counts().to_string())
    amb = frases["ambigua"].sum()
    print(f"\nFrases cujo mesmo texto aparece em mais de um nível: {amb} "
          f"({100 * amb / len(frases):.1f}%)")
    print("Essas frases têm rótulo ambíguo se a tarefa for de 3 classes por frase.")

    df.to_csv(SAIDA / "pares.csv", index=False, encoding="utf-8")
    frases.to_csv(SAIDA / "frases_niveis.csv", index=False, encoding="utf-8")
    print(f"\nSalvos: {SAIDA / 'pares.csv'} e {SAIDA / 'frases_niveis.csv'}")
    print("Cole esta saída na conversa para o próximo passo.")


if __name__ == "__main__":
    main()
