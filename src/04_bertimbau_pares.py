"""Etapa 4: cross-encoder (BERTimbau ou outro BERT) para comparar pares de frases.

Lê as duas frases juntas ([CLS] frase 1 [SEP] frase 2 [SEP]) e decide qual é mais simples.
Rótulos do PorSimplesSent: 0 = frase 1 mais simples, 1 = iguais, 2 = frase 2 mais simples.

Duas formulações (--tarefa):
  direcao       treina só nos pares alterados (0 ou 2). Na predição, frases idênticas
                recebem 'iguais' por uma porta de identidade. É o modo principal.
  tres_classes  treina em todos os pares, ponta a ponta, com --perda ce ou ordinal.

Componentes da proposta (cada um liga e desliga, para a ablação):
  --atributos simples      concatena ao [CLS] a DIFERENÇA de atributos linguísticos
                           (frase 2 menos frase 1). Plano B enquanto o NILC-Metrix não entra.
  --antissimetria aumento  acrescenta ao treino cada par com a ordem trocada (rótulo invertido)
  --antissimetria tta      na predição, faz a média da previsão com a do par trocado
  --antissimetria ambos    aumento + tta

Exemplos (no Colab, com GPU):
  python src/04_bertimbau_pares.py --nome A --semente 0
  python src/04_bertimbau_pares.py --nome D --atributos simples --antissimetria ambos --semente 0
  python src/04_bertimbau_pares.py --nome P3_ord --tarefa tres_classes --perda ordinal
  python src/04_bertimbau_pares.py --nome mbert_A --modelo bert-base-multilingual-cased
Teste rápido do código:  --limite 64 --epocas 1

Entrada: data/pares.csv (gerado por 02_preparar_dados.py)
Saídas:  results/bertimbau_resultados.csv (uma linha por cenário e execução)
         results/preds/<nome>_s<semente>.csv (previsões no teste, para análise de erros)
"""

import argparse
import copy
import random
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score
from torch import nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

DADOS = Path("data/pares.csv")
RESULTADOS = Path("results")


# ------------------------------------------------------------------ utilidades
def fixar_semente(semente):
    random.seed(semente)
    np.random.seed(semente)
    torch.manual_seed(semente)
    torch.cuda.manual_seed_all(semente)


def identicas(df):
    return (df["sentence1"].str.strip() == df["sentence2"].str.strip()).to_numpy()


def metricas(y, p, cenario):
    # Em 'alterados' só existem os rótulos 0 e 2, mas prever 1 continua sendo erro.
    # Por isso o F1 usa [0, 2] e o QWK usa sempre [0, 1, 2] (mesmo critério do script 03).
    labels_f1 = [0, 1, 2] if cenario == "completo" else [0, 2]
    return {
        "acuracia": accuracy_score(y, p),
        "f1_macro": f1_score(y, p, labels=labels_f1, average="macro", zero_division=0),
        "qwk": cohen_kappa_score(y, p, labels=[0, 1, 2], weights="quadratic"),
    }


def avaliar(df, pred):
    pred = pd.Series(pred, index=df.index)
    saida = {}
    for cenario, sub in (("completo", df), ("alterados", df[df["changed"] == "S"])):
        saida[cenario] = metricas(sub["label"], pred[sub.index], cenario)
    return saida


# ------------------------------------------------------------------- atributos
NOMES_ATRIBUTOS = ["n_palavras", "n_caracteres", "tam_medio_palavra", "n_virgulas",
                   "n_palavras_longas"]


def atributos_simples(texto):
    """Plano B para o NILC-Metrix: atributos de superfície, simples e rápidos."""
    palavras = re.findall(r"\w+", texto)
    n = max(len(palavras), 1)
    return [len(palavras), len(texto), sum(len(p) for p in palavras) / n,
            texto.count(","), sum(len(p) >= 7 for p in palavras)]


def diferenca_atributos(frases1, frases2):
    """atributos(frase 2) - atributos(frase 1). Troca de ordem inverte o sinal."""
    a1 = np.array([atributos_simples(t) for t in frases1], dtype=np.float32)
    a2 = np.array([atributos_simples(t) for t in frases2], dtype=np.float32)
    return a2 - a1


# --------------------------------------------------------------------- dados
class Pares(Dataset):
    def __init__(self, s1, s2, feats, y):
        self.s1, self.s2, self.feats, self.y = s1, s2, feats, y

    def __len__(self):
        return len(self.s1)

    def __getitem__(self, i):
        return self.s1[i], self.s2[i], self.feats[i], self.y[i]


def montar(df, args, escala, trocar=False):
    """Monta um conjunto de exemplos. Com trocar=True, inverte a ordem das frases."""
    if args.tarefa == "direcao":
        df = df[df["changed"] == "S"]
    s1, s2 = df["sentence1"].tolist(), df["sentence2"].tolist()
    y = df["label"].to_numpy()
    if args.tarefa == "direcao":
        y = (y == 2).astype(int)  # 1 = frase 2 mais simples
    feats = (diferenca_atributos(s1, s2) / escala if args.atributos == "simples"
             else np.zeros((len(df), 0), dtype=np.float32))
    if trocar:
        s1, s2 = s2, s1
        feats = -feats
        y = (1 - y) if args.tarefa == "direcao" else (2 - y)
    return s1, s2, feats, y


def juntar(a, b):
    return a[0] + b[0], a[1] + b[1], np.concatenate([a[2], b[2]]), np.concatenate([a[3], b[3]])


def fazer_collate(tok, max_len):
    def collate(lote):
        s1, s2, f, y = zip(*lote)
        enc = tok(list(s1), list(s2), truncation=True, max_length=max_len,
                  padding=True, return_tensors="pt")
        return (enc, torch.tensor(np.array(f), dtype=torch.float32),
                torch.tensor(np.array(y), dtype=torch.long))
    return collate


# -------------------------------------------------------------------- modelo
class CrossEncoder(nn.Module):
    def __init__(self, nome_modelo, n_feats, n_saidas, dropout=0.1):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(nome_modelo)
        self.drop = nn.Dropout(dropout)
        self.cabeca = nn.Linear(self.encoder.config.hidden_size + n_feats, n_saidas)

    def forward(self, enc, feats):
        cls = self.encoder(**enc).last_hidden_state[:, 0]
        x = torch.cat([cls, feats], dim=-1) if feats.shape[1] else cls
        return self.cabeca(self.drop(x))


def perda(logits, y, tipo):
    if tipo == "ordinal":  # limiares cumulativos: P(y>0) e P(y>1)
        alvo = torch.stack([(y > 0).float(), (y > 1).float()], dim=1)
        return nn.functional.binary_cross_entropy_with_logits(logits, alvo)
    return nn.functional.cross_entropy(logits, y)


def probs_classes(logits, tipo):
    if tipo == "ordinal":
        s = torch.sigmoid(logits)
        p = torch.stack([1 - s[:, 0], (s[:, 0] - s[:, 1]).clamp(min=0), s[:, 1]], dim=1)
        return p / p.sum(dim=1, keepdim=True)
    return torch.softmax(logits, dim=-1)


@torch.no_grad()
def prever_probs(modelo, dados, tok, args, dispositivo):
    modelo.eval()
    laco = DataLoader(Pares(*dados), batch_size=64, shuffle=False,
                      collate_fn=fazer_collate(tok, args.max_len))
    saidas = []
    for enc, feats, _ in laco:
        enc, feats = enc.to(dispositivo), feats.to(dispositivo)
        with torch.autocast(device_type="cuda", dtype=torch.float16,
                            enabled=dispositivo == "cuda"):
            logits = modelo(enc, feats)
        saidas.append(probs_classes(logits.float(), args.perda).cpu().numpy())
    return np.concatenate(saidas)


def prever_rotulos(modelo, df, args, escala, tok, dispositivo):
    """Devolve os rótulos 0/1/2 para todos os pares de df, aplicando TTA e a porta."""
    base = df if args.tarefa == "tres_classes" else df[df["changed"] == "S"]
    if args.tarefa == "direcao":
        # a porta cuida dos idênticos; o modelo só vê os que diferem
        base = df[~identicas(df)]
    ex = montar_sem_filtro(base, args, escala, trocar=False)
    probs = prever_probs(modelo, ex, tok, args, dispositivo)
    if args.antissimetria in ("tta", "ambos"):
        ex_t = montar_sem_filtro(base, args, escala, trocar=True)
        probs = (probs + prever_probs(modelo, ex_t, tok, args, dispositivo)[:, ::-1]) / 2
    escolha = probs.argmax(axis=1)
    pred = pd.Series(1, index=df.index)  # padrão: 'iguais' (cobre a porta de identidade)
    if args.tarefa == "direcao":
        pred[base.index] = 2 * escolha  # 0 -> frase 1 mais simples, 1 -> frase 2 (rótulo 2)
    else:
        pred[base.index] = escolha
    return pred.to_numpy()


def montar_sem_filtro(df, args, escala, trocar):
    """Como montar(), mas sem filtrar por 'changed' (o filtro já foi feito antes)."""
    s1, s2 = df["sentence1"].tolist(), df["sentence2"].tolist()
    y = df["label"].to_numpy()
    if args.tarefa == "direcao":
        y = (y == 2).astype(int)
    feats = (diferenca_atributos(s1, s2) / escala if args.atributos == "simples"
             else np.zeros((len(df), 0), dtype=np.float32))
    if trocar:
        s1, s2, feats = s2, s1, -feats
        y = (1 - y) if args.tarefa == "direcao" else (2 - y)
    return s1, s2, feats, y


# ------------------------------------------------------------------- execução
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--nome", default=None, help="nome da configuração (para os resultados)")
    ap.add_argument("--modelo", default="neuralmind/bert-base-portuguese-cased")
    ap.add_argument("--tarefa", choices=["direcao", "tres_classes"], default="direcao")
    ap.add_argument("--perda", choices=["ce", "ordinal"], default="ce",
                    help="ordinal só vale para tres_classes")
    ap.add_argument("--atributos", choices=["nenhum", "simples"], default="nenhum")
    ap.add_argument("--antissimetria", choices=["nenhuma", "aumento", "tta", "ambos"],
                    default="nenhuma")
    ap.add_argument("--semente", type=int, default=0)
    ap.add_argument("--epocas", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--max_len", type=int, default=160)
    ap.add_argument("--limite", type=int, default=None, help="usa só N pares por partição (teste)")
    args = ap.parse_args()

    if args.perda == "ordinal" and args.tarefa == "direcao":
        ap.error("--perda ordinal só faz sentido com --tarefa tres_classes")
    nome = args.nome or (f"{args.modelo.split('/')[-1]}_{args.tarefa}_{args.perda}"
                         f"_attr-{args.atributos}_antis-{args.antissimetria}")
    dispositivo = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Configuração: {nome} | semente {args.semente} | dispositivo: {dispositivo}")
    fixar_semente(args.semente)

    df = pd.read_csv(DADOS)
    for col in ("sentence1", "sentence2"):
        df[col] = df[col].fillna("").astype(str)
    partes = {p: df[df["particao"] == p] for p in ("train", "validation", "test")}
    if args.limite:
        partes = {p: d.head(args.limite) for p, d in partes.items()}
    treino, validacao, teste = partes["train"], partes["validation"], partes["test"]

    # escala dos atributos: só divisão pelo desvio padrão do treino (sem centralizar,
    # para manter a antissimetria: trocar a ordem das frases só inverte o sinal)
    base_treino = treino[treino["changed"] == "S"] if args.tarefa == "direcao" else treino
    escala = 1.0
    if args.atributos == "simples":
        d = diferenca_atributos(base_treino["sentence1"].tolist(), base_treino["sentence2"].tolist())
        escala = d.std(axis=0) + 1e-6
    n_feats = len(NOMES_ATRIBUTOS) if args.atributos == "simples" else 0

    tok = AutoTokenizer.from_pretrained(args.modelo)
    ex_treino = montar(treino, args, escala)
    if args.antissimetria in ("aumento", "ambos"):
        ex_treino = juntar(ex_treino, montar(treino, args, escala, trocar=True))
    print(f"Exemplos de treino: {len(ex_treino[0])}")

    # quantos pares passam do limite de tokens
    amostra = list(zip(ex_treino[0][:2000], ex_treino[1][:2000]))
    if amostra:
        comp = [len(tok(a, b)["input_ids"]) for a, b in amostra]
        print(f"Pares acima de {args.max_len} tokens (amostra): "
              f"{100 * np.mean(np.array(comp) > args.max_len):.1f}% | máx {max(comp)}")

    n_saidas = {"direcao": 2, "tres_classes": 2 if args.perda == "ordinal" else 3}[args.tarefa]
    modelo = CrossEncoder(args.modelo, n_feats, n_saidas).to(dispositivo)

    laco = DataLoader(Pares(*ex_treino), batch_size=args.batch, shuffle=True,
                      collate_fn=fazer_collate(tok, args.max_len))
    otim = torch.optim.AdamW(modelo.parameters(), lr=args.lr, weight_decay=0.01)
    passos = len(laco) * args.epocas
    sched = get_linear_schedule_with_warmup(otim, int(0.1 * passos), passos)
    scaler = torch.amp.GradScaler("cuda", enabled=dispositivo == "cuda")

    melhor = (-1.0, None, 0)
    inicio = time.time()
    for ep in range(1, args.epocas + 1):
        modelo.train()
        total = 0.0
        for enc, feats, y in laco:
            enc, feats, y = enc.to(dispositivo), feats.to(dispositivo), y.to(dispositivo)
            otim.zero_grad()
            with torch.autocast(device_type="cuda", dtype=torch.float16,
                                enabled=dispositivo == "cuda"):
                logits = modelo(enc, feats)
            p = perda(logits.float(), y, args.perda)
            scaler.scale(p).backward()
            scaler.unscale_(otim)
            nn.utils.clip_grad_norm_(modelo.parameters(), 1.0)
            scaler.step(otim)
            scaler.update()
            sched.step()
            total += p.item()
        pred_va = prever_rotulos(modelo, validacao, args, escala, tok, dispositivo)
        f1_va = avaliar(validacao, pred_va)["completo"]["f1_macro"]
        print(f"época {ep}: perda {total / len(laco):.4f} | F1 macro validação {f1_va:.4f} "
              f"| {time.time() - inicio:.0f}s")
        if f1_va > melhor[0]:
            estado = {k: v.detach().cpu().clone() for k, v in modelo.state_dict().items()}
            melhor = (f1_va, estado, ep)

    modelo.load_state_dict(melhor[1])
    pred_te = prever_rotulos(modelo, teste, args, escala, tok, dispositivo)
    res = avaliar(teste, pred_te)
    print(f"\nMelhor época: {melhor[2]} (F1 validação {melhor[0]:.4f})")
    for cenario, m in res.items():
        print(f"TESTE [{cenario}]  acurácia {m['acuracia']:.3f}  "
              f"F1 macro {m['f1_macro']:.3f}  QWK {m['qwk']:.3f}")

    (RESULTADOS / "preds").mkdir(parents=True, exist_ok=True)
    saida = RESULTADOS / "bertimbau_resultados.csv"
    linhas = [{"nome": nome, "semente": args.semente, "modelo": args.modelo,
               "tarefa": args.tarefa, "perda": args.perda, "atributos": args.atributos,
               "antissimetria": args.antissimetria, "epoca": melhor[2],
               "f1_validacao": melhor[0], "cenario": c, **m} for c, m in res.items()]
    pd.DataFrame(linhas).to_csv(saida, mode="a", header=not saida.exists(), index=False)
    pd.DataFrame({"indice": teste.index, "label": teste["label"].to_numpy(),
                  "pred": pred_te}).to_csv(RESULTADOS / "preds" / f"{nome}_s{args.semente}.csv",
                                           index=False)
    print(f"Salvo em {saida}")


if __name__ == "__main__":
    main()
