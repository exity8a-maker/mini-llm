"""Converte um checkpoint PyTorch (.pt) para NumPy (.npz), para rodar sem PyTorch (ex.: Pydroid 3).

Uso: python export_numpy.py chat.pt chat.npz          (float16)
     python export_numpy.py chat.pt chat.npz --int8   (int8: metade do tamanho de novo)
"""
import json
import sys

import numpy as np
import torch

src, dst = sys.argv[1], sys.argv[2]
int8 = "--int8" in sys.argv
ck = torch.load(src, map_location="cpu")
arrays = {}
for k, v in ck["model"].items():
    if k.endswith(".mask"):
        continue
    a = v.float().numpy()
    if int8 and a.ndim == 2:  # matriz: guarda inteiros de -127 a 127 + uma escala por linha
        s = np.abs(a).max(1, keepdims=True) / 127 + 1e-12
        arrays[k + "__q"] = np.round(a / s).astype(np.int8)
        arrays[k + "__s"] = s.astype(np.float32)
    else:
        arrays[k] = a.astype(np.float16)
np.savez_compressed(dst, config=json.dumps(ck["config"]), **arrays)
print(f"Salvo em {dst}")
