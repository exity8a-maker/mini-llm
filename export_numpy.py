"""Converte um checkpoint PyTorch (.pt) para NumPy (.npz), para rodar sem PyTorch (ex.: Pydroid 3).

Uso: python export_numpy.py chat.pt chat.npz
"""
import json
import sys

import numpy as np
import torch

src, dst = sys.argv[1], sys.argv[2]
ck = torch.load(src, map_location="cpu")
arrays = {k: v.numpy().astype(np.float16) for k, v in ck["model"].items() if not k.endswith(".mask")}  # float16: metade do tamanho
np.savez_compressed(dst, config=json.dumps(ck["config"]), **arrays)
print(f"Salvo em {dst}")
