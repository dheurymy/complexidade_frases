"""Etapa 1: inspecionar o PorSimplesSent.

Objetivo: descobrir as configurações, colunas e contagens reais do dataset,
antes de derivar as 3 classes (original, natural, strong). Nada aqui assume
nomes de colunas além do que o próprio dataset informar.

Uso:  python src/01_inspecionar_dataset.py
"""

from collections import Counter

from datasets import get_dataset_config_names, load_dataset

REPO = "ruanchaves/porsimplessent"


def carregar(config=None):
    try:
        return load_dataset(REPO, config, trust_remote_code=True)
    except Exception as erro:  # noqa: BLE001
        print(f"  Falha ao carregar (config={config!r}): {erro}")
        return None


def main():
    print(f"Dataset: {REPO}\n")

    try:
        configs = get_dataset_config_names(REPO, trust_remote_code=True)
    except Exception as erro:  # noqa: BLE001
        print(f"Não consegui listar configurações: {erro}")
        configs = []
    print(f"Configurações encontradas: {configs or 'nenhuma (usando a padrão)'}\n")

    for config in (configs or [None]):
        print("=" * 70)
        print(f"Configuração: {config!r}")
        ds = carregar(config)
        if ds is None:
            continue

        for nome_split, split in ds.items():
            print(f"\n--- split '{nome_split}': {len(split)} exemplos ---")
            print("Colunas:", split.column_names)
            print("Tipos:", split.features)

            for i in range(min(3, len(split))):
                print(f"\nExemplo {i}:")
                for coluna, valor in split[i].items():
                    print(f"  {coluna}: {valor}")

            for coluna in split.column_names:
                if "label" in coluna.lower():
                    contagem = Counter(split[coluna])
                    print(f"\nDistribuição de '{coluna}':", dict(contagem))

            for coluna in split.column_names:
                if "id" in coluna.lower():
                    print(f"Valores distintos em '{coluna}':", len(set(split[coluna])))

    print("\nPronto. Cole esta saída na conversa para o próximo passo.")


if __name__ == "__main__":
    main()
