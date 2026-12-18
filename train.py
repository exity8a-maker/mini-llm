"""Treina o mini GPT em um arquivo de texto.

Uso: python train.py --data data/input.txt --steps 3000
"""
import argparse
import math
import time
from dataclasses import asdict

import torch

from model import GPT, GPTConfig
from tokenizer import CharTokenizer

p = argparse.ArgumentParser()
p.add_argument("--data", default="data/machado.txt")
p.add_argument("--out", default="model.pt")
p.add_argument("--steps", type=int, default=3000)
p.add_argument("--batch", type=int, default=32)
p.add_argument("--block", type=int, default=128)
p.add_argument("--layers", type=int, default=4)
p.add_argument("--heads", type=int, default=4)
p.add_argument("--embd", type=int, default=128)
p.add_argument("--lr", type=float, default=3e-4)
p.add_argument("--init", default=None, help="checkpoint para fine-tuning (reusa vocab.json)")
p.add_argument("--vocab", default=None, help="usa um vocabulário já existente (ex: vocab.json) ao treinar do zero")
args = p.parse_args()

device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
torch.manual_seed(42)

text = open(args.data, encoding="utf-8").read()
if args.init or args.vocab:  # mantém o vocabulário (o celular depende dele)
    tok = CharTokenizer.load(args.vocab or "vocab.json")
    conhecidos = set(tok.chars)
    text = "".join(c for c in text if c in conhecidos)
else:
    tok = CharTokenizer(text)
    tok.save("vocab.json")
data = torch.tensor(tok.encode(text), dtype=torch.long)
n = int(0.9 * len(data))
train_data, val_data = data[:n], data[n:]
print(f"{len(text):,} caracteres | vocab {tok.vocab_size} | device {device}")

if args.init:
    base = torch.load(args.init, map_location="cpu")
    cfg = GPTConfig(**base["config"])
    sd = base["model"]
    if args.block > cfg.block_size:  # aumenta a memória (contexto) do modelo
        old = cfg.block_size
        cfg.block_size = args.block
        pe = sd["pos_emb.weight"]
        reps = -(-args.block // old)
        sd["pos_emb.weight"] = pe.repeat(reps, 1)[:args.block].clone()
        sd = {k: v for k, v in sd.items() if not k.endswith(".mask")}
        print(f"Contexto aumentado de {old} para {args.block} caracteres")
    model = GPT(cfg)
    model.load_state_dict(sd, strict=False)
    model.to(device)
    print(f"Fine-tuning a partir de {args.init}")
else:
    cfg = GPTConfig(vocab_size=tok.vocab_size, block_size=args.block,
                    n_layer=args.layers, n_head=args.heads, n_embd=args.embd)
    model = GPT(cfg).to(device)
print(f"{sum(p.numel() for p in model.parameters())/1e6:.2f}M parâmetros")
opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
amp = device == "cuda"  # na placa de vídeo usa meia precisão: bem mais rápido
scaler = torch.amp.GradScaler("cuda", enabled=amp)


def batch(split):
    d = train_data if split == "train" else val_data
    ix = torch.randint(len(d) - cfg.block_size - 1, (args.batch,))
    x = torch.stack([d[i:i + cfg.block_size] for i in ix])
    y = torch.stack([d[i + 1:i + cfg.block_size + 1] for i in ix])
    return x.to(device), y.to(device)


@torch.no_grad()
def evaluate():
    model.eval()
    out = {}
    for s in ("train", "val"):
        out[s] = sum(model(*batch(s))[1].item() for _ in range(20)) / 20
    model.train()
    return out


t0 = time.time()
for step in range(args.steps + 1):
    if step % 250 == 0:
        l = evaluate()
        print(f"step {step:5d} | train {l['train']:.3f} | val {l['val']:.3f} | {time.time()-t0:.0f}s", flush=True)
        if step and step % 1000 == 0:  # salva o progresso
            torch.save({"config": asdict(cfg), "model": model.state_dict()}, args.out)
    # taxa de aprendizado: aquecimento curto + queda em cosseno
    warm = min(200, args.steps // 10)
    frac = step / warm if step < warm else 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, args.steps - warm)))
    for g in opt.param_groups:
        g["lr"] = args.lr * max(frac, 0.1)
    with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp):
        _, loss = model(*batch("train"))
    opt.zero_grad(set_to_none=True)
    scaler.scale(loss).backward()
    scaler.unscale_(opt)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    scaler.step(opt)
    scaler.update()

torch.save({"config": asdict(cfg), "model": model.state_dict()}, args.out)
print(f"Salvo em {args.out}")
