"""Monta data/chat2.txt: perguntas reais (Alpaca/Dolly em pt-BR) + conversas manuais + dataset sintético antigo."""
import json
import random
import sys

import pyarrow.parquet as pq

sys.path.insert(0, "data")
from conversas_manuais import CONVERSAS  # noqa: E402

random.seed(0)
VOCAB = set(json.load(open("vocab.json", encoding="utf-8")))
MAX = 240  # cabe no contexto de 256 caracteres


def limpa(s):
    s = " ".join(s.replace("\n", " ").split())
    s = s.replace("“", '"').replace("”", '"').replace("‘", "'").replace("–", "-")
    return "".join(c for c in s if c in VOCAB)


RUINS = ("def ", "print", "html", "código", "codigo", "python", "java", "sql", "string", "função", "Hello", "array",
         "frase em inglês", "traduz", "Traduz", "inglês", "Inverta", "Reverta", "Reverter", "{", "}", "=")


def par(q, a):
    bruto = " ".join((q + " " + a).split())
    if any(c not in VOCAB for c in bruto.replace("“", '"').replace("”", '"').replace("‘", "'").replace("–", "-")):
        return None  # tinha símbolos que a IA não conhece
    if any(r in bruto for r in RUINS):
        return None
    q, a = limpa(q), limpa(a)
    if not q or not a:
        return None
    t = f"Usuário: {q}\nIA: {a}\n"
    return t if len(t) <= MAX else None


pares = []
for r in pq.read_table("data/hf/alpaca.parquet").to_pylist():
    q = r["instruction"] + (" " + r["input"] if r["input"] else "")
    pares.append(par(q, r["output"]))
for l in open("data/hf/dolly.jsonl", encoding="utf-8"):
    r = json.loads(l)
    if r["context"]:
        continue
    pares.append(par(r["instruction"], r["response"]))
pares = [p for p in pares if p]
print("pares reais:", len(pares))

blocos = [p + "\n" for p in pares]
for _ in range(60):  # conversas manuais repetidas com peso
    for conv in CONVERSAS:
        blocos.append("".join(f"Usuário: {q}\nIA: {a}\n" for q, a in conv) + "\n")
antigo = open("data/chat.txt", encoding="utf-8").read().split("\n\n")
blocos += [b + "\n\n" for b in random.sample(antigo, 6000)]
random.shuffle(blocos)
open("data/chat2.txt", "w", encoding="utf-8").write("".join(blocos))
print("blocos:", len(blocos))
