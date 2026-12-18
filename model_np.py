"""Mesmo mini GPT de model.py, mas só com NumPy (só inferência, sem treino)."""
import json

import numpy as np


def layer_norm(x, w, b, eps=1e-5):
    m = x.mean(-1, keepdims=True)
    v = x.var(-1, keepdims=True)
    return (x - m) / np.sqrt(v + eps) * w + b


def gelu(x):  # GELU exato (igual ao nn.GELU do PyTorch)
    from math import erf, sqrt
    return 0.5 * x * (1 + np.vectorize(erf)(x / sqrt(2)))


def softmax(x):
    e = np.exp(x - x.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


class GPTNumpy:
    def __init__(self, path):
        d = np.load(path)
        self.cfg = json.loads(str(d["config"]))
        self.w = {k: d[k].astype(np.float32) for k in d.files if k != "config"}

    def logits(self, ids):
        w, c = self.w, self.cfg
        T, H = len(ids), c["n_head"]
        x = w["tok_emb.weight"][ids] + w["pos_emb.weight"][:T]
        mask = np.triu(np.full((T, T), -np.inf, dtype=np.float32), 1)
        for i in range(c["n_layer"]):
            p = f"blocks.{i}."
            h = layer_norm(x, w[p + "ln1.weight"], w[p + "ln1.bias"])
            qkv = h @ w[p + "attn.qkv.weight"].T + w[p + "attn.qkv.bias"]
            q, k, v = np.split(qkv, 3, axis=-1)
            q, k, v = (t.reshape(T, H, -1).transpose(1, 0, 2) for t in (q, k, v))
            att = softmax(q @ k.transpose(0, 2, 1) / np.sqrt(q.shape[-1]) + mask)
            y = (att @ v).transpose(1, 0, 2).reshape(T, -1)
            x = x + y @ w[p + "attn.proj.weight"].T + w[p + "attn.proj.bias"]
            h = layer_norm(x, w[p + "ln2.weight"], w[p + "ln2.bias"])
            h = gelu(h @ w[p + "mlp.0.weight"].T + w[p + "mlp.0.bias"])
            x = x + h @ w[p + "mlp.2.weight"].T + w[p + "mlp.2.bias"]
        x = layer_norm(x, w["ln_f.weight"], w["ln_f.bias"])
        return x @ w["tok_emb.weight"].T  # head compartilha pesos com o embedding

    def generate(self, ids, max_new_tokens, temperature=0.8, top_k=40):
        ids = list(ids)
        rng = np.random.default_rng()
        for _ in range(max_new_tokens):
            lg = self.logits(ids[-self.cfg["block_size"]:])[-1] / max(temperature, 1e-5)
            if top_k:
                kth = np.sort(lg)[-min(top_k, len(lg))]
                lg = np.where(lg < kth, -np.inf, lg)
            p = softmax(lg)
            nxt = int(rng.choice(len(p), p=p))
            ids.append(nxt)
            yield nxt
