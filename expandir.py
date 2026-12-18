"""Expande o cérebro: dobra o número de camadas sem esquecer o que ela já sabe.

Cada camada nova começa como cópia da anterior, mas com a saída zerada:
no início ela não muda nada (a IA responde igual), e o treino vai dando função a ela.

Uso: python expandir.py chat.pt grande.pt
"""
import sys

import torch

src, dst = sys.argv[1], sys.argv[2]
ck = torch.load(src, map_location="cpu")
cfg, sd = dict(ck["config"]), ck["model"]
L = cfg["n_layer"]
novo = {k: v for k, v in sd.items() if not k.startswith("blocks.")}
j = 0
for i in range(L):
    camada = {k[len(f"blocks.{i}."):]: v for k, v in sd.items() if k.startswith(f"blocks.{i}.")}
    for copia in (False, True):
        for k, v in camada.items():
            v = v.clone()
            if copia and k.split(".")[0] in ("attn", "mlp") and (k.startswith("attn.proj") or k.startswith("mlp.2")):
                v.zero_()
            novo[f"blocks.{j}.{k}"] = v
        j += 1
cfg["n_layer"] = 2 * L
torch.save({"config": cfg, "model": novo}, dst)
n = sum(v.numel() for k, v in novo.items() if not k.endswith(".mask"))
print(f"{L} -> {2 * L} camadas, {n / 1e6:.2f}M parâmetros (contando pesos repetidos) -> {dst}")
