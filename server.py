"""Servidor FastAPI que serve o mini LLM (com streaming).

Variável MODEL escolhe o checkpoint (padrão: chat.pt; use machado.pt para o modelo base).
"""
import os
import sys

try:
    import torch
except ImportError:  # sem PyTorch (ex.: celular/Pydroid): usa a versão leve com NumPy
    try:
        os.chdir(os.path.dirname(os.path.abspath(__file__)))
    except NameError:
        pass
    sys.path.insert(0, os.getcwd())
    import runpy
    runpy.run_path("server_lite.py", run_name="__main__")
    raise SystemExit
from fastapi import FastAPI
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from model import GPT, GPTConfig
from tokenizer import CharTokenizer

tok = CharTokenizer.load("vocab.json")
ckpt = torch.load(os.environ.get("MODEL", "chat.pt"), map_location="cpu")
model = GPT(GPTConfig(**ckpt["config"]))
model.load_state_dict(ckpt["model"])
model.eval()

app = FastAPI(title="Mini LLM")
app.mount("/static", StaticFiles(directory="static"), name="static")


class GenReq(BaseModel):
    prompt: str
    max_tokens: int = 300
    temperature: float = 0.8
    top_k: int = 40


class Msg(BaseModel):
    role: str  # "user" ou "assistant"
    content: str


class ChatReq(BaseModel):
    messages: list[Msg]
    max_tokens: int = 200
    temperature: float = 0.5
    top_k: int = 20


@app.get("/")
def index():
    return FileResponse("static/index.html")


@app.post("/generate")
def generate(r: GenReq):
    """Completa texto livremente."""
    idx = torch.tensor([tok.encode(r.prompt) or [0]], dtype=torch.long)
    n = max(1, min(r.max_tokens, 2000))

    def stream():
        for t in model.generate(idx, n, r.temperature, r.top_k):
            yield tok.decode([t])

    return StreamingResponse(stream(), media_type="text/plain; charset=utf-8")


@app.post("/chat")
def chat(r: ChatReq):
    """Monta o histórico no formato de treino e gera a resposta até a quebra de linha."""
    prompt = "".join(
        f"{'Usuário' if m.role == 'user' else 'IA'}: {m.content.strip()}\n" for m in r.messages
    ) + "IA:"
    ids = tok.encode(prompt)[-model.cfg.block_size:]
    idx = torch.tensor([ids], dtype=torch.long)
    n = max(1, min(r.max_tokens, 1000))

    def stream():
        first = True
        for t in model.generate(idx, n, r.temperature, r.top_k):
            ch = tok.decode([t])
            if ch == "\n":
                break
            if first and ch == " ":
                first = False
                continue
            first = False
            yield ch

    return StreamingResponse(stream(), media_type="text/plain; charset=utf-8")
