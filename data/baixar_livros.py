"""Baixa todos os livros em português do Projeto Gutenberg e junta num arquivo limpo.

Uso: python data/baixar_livros.py   ->  data/livros/*.txt  e  data/biblioteca.txt
"""
import collections
import csv
import io
import os
import re
import time
import urllib.request

PASTA = "data/livros"
os.makedirs(PASTA, exist_ok=True)


def baixar():
    cat = urllib.request.urlopen("https://www.gutenberg.org/cache/epub/feeds/pg_catalog.csv").read().decode()
    ids = [r["Text#"] for r in csv.DictReader(io.StringIO(cat)) if r["Language"] == "pt" and r["Type"] == "Text"]
    print(len(ids), "livros em português")
    for i in ids:
        dst = f"{PASTA}/{i}.txt"
        if os.path.exists(dst):
            continue
        try:
            urllib.request.urlretrieve(f"https://www.gutenberg.org/cache/epub/{i}/pg{i}.txt", dst)
        except Exception as e:
            print("falhou", i, e)
        time.sleep(0.5)


def limpar(t):
    t = t.replace("\r", "")
    t = re.split(r"\*\*\* ?START OF[^\n]*", t, maxsplit=1)[-1]
    t = re.split(r"\*\*\* ?END OF", t, maxsplit=1)[0]
    t = t.replace("_", "")
    t = re.sub(r"[ \t]+\n", "\n", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()


def juntar(min_freq=2000):
    textos = [limpar(open(os.path.join(PASTA, f), encoding="utf-8", errors="ignore").read())
              for f in sorted(os.listdir(PASTA)) if f.endswith(".txt")]
    tudo = "\n\n".join(t for t in textos if len(t) > 5000)
    # remove caracteres raros (mantém o vocabulário pequeno)
    freq = collections.Counter(tudo)
    raros = {c for c, n in freq.items() if n < min_freq}
    tudo = "".join(c for c in tudo if c not in raros)
    open("data/biblioteca.txt", "w", encoding="utf-8").write(tudo)
    print(f"{len(textos)} livros, {len(tudo):,} caracteres, {len(set(tudo))} caracteres diferentes")


if __name__ == "__main__":
    baixar()
    juntar()
