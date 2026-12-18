# Mini LLM - versao celular (Pydroid 3). So precisa de numpy.
# Cole tudo no Pydroid e aperte o botao amarelo. Depois abra no navegador: localhost:8000
import json, os, urllib.request, webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import numpy as np

URL = "https://raw.githubusercontent.com/exity8a-maker/mini-llm/main/chat.npz"
VERSAO = 4  # muda quando o cerebro e retreinado
ARQ = os.path.join(os.path.expanduser("~"), "mini_llm_v%d.npz" % VERSAO)
CHARS = ["\n", " ", "!", "\"", "$", "&", "'", "(", ")", "*", "+", ",", "-", ".", "0", "1", "2", "3", "4", "5", "6", "7", "8", "9", ":", ";", "=", "?", "A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M", "N", "O", "P", "Q", "R", "S", "T", "U", "V", "W", "X", "Y", "Z", "[", "]", "^", "a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l", "m", "n", "o", "p", "q", "r", "s", "t", "u", "v", "w", "x", "y", "z", "{", "|", "ª", "«", "º", "»", "Á", "Ã", "Ç", "É", "Ó", "à", "á", "â", "ã", "ç", "è", "é", "ê", "í", "ñ", "ò", "ó", "ô", "õ", "ú", "ſ", "—", "’", "„"]
STOI = {c: i for i, c in enumerate(CHARS)}
HTML = '<!DOCTYPE html>\n<html lang="pt-BR"><head><meta charset="utf-8"><title>Mini LLM</title>\n<meta name="viewport" content="width=device-width,initial-scale=1">\n<style>\n *{box-sizing:border-box}\n body{font-family:system-ui,sans-serif;margin:0;background:#111;color:#eee;display:flex;flex-direction:column;height:100vh}\n header{padding:14px 20px;border-bottom:1px solid #2a2a2a;display:flex;justify-content:space-between;align-items:center}\n header h1{font-size:18px;margin:0}\n header button{background:none;border:1px solid #444;color:#ccc;border-radius:6px;padding:6px 10px;cursor:pointer}\n #log{flex:1;overflow-y:auto;padding:20px;max-width:760px;width:100%;margin:0 auto}\n .m{padding:10px 14px;border-radius:14px;margin:8px 0;max-width:80%;white-space:pre-wrap;line-height:1.4}\n .user{background:#4f7cff;margin-left:auto}\n .assistant{background:#222}\n form{display:flex;gap:8px;padding:14px;max-width:760px;width:100%;margin:0 auto}\n input{flex:1;background:#1c1c1c;color:#eee;border:1px solid #333;border-radius:10px;padding:12px;font-size:15px}\n form button{background:#4f7cff;color:#fff;border:0;border-radius:10px;padding:0 18px;font-size:15px;cursor:pointer}\n button:disabled{opacity:.5}\n</style></head><body>\n<header><h1>🧠 Mini LLM</h1><button id="clear">Nova conversa</button></header>\n<div id="log"></div>\n<form id="f"><input id="q" placeholder="Digite sua mensagem..." autocomplete="off" autofocus><button id="go">Enviar</button></form>\n<script>\nlet msgs = [];\nconst add = (role, text) => { const d = document.createElement(\'div\'); d.className = \'m \' + role;\n  d.textContent = text; log.appendChild(d); log.scrollTop = log.scrollHeight; return d; };\nclear.onclick = () => { msgs = []; log.innerHTML = \'\'; };\nf.onsubmit = async e => {\n  e.preventDefault(); const text = q.value.trim(); if (!text) return;\n  q.value = \'\'; go.disabled = true;\n  msgs.push({role:\'user\', content:text}); add(\'user\', text);\n  const el = add(\'assistant\', \'...\');\n  const res = await fetch(\'/chat\', {method:\'POST\', headers:{\'Content-Type\':\'application/json\'},\n    body: JSON.stringify({messages: msgs})});\n  el.textContent = await res.text(); log.scrollTop = log.scrollHeight;\n  msgs.push({role:\'assistant\', content:el.textContent});\n  go.disabled = false; q.focus();\n};\n</script></body></html>\n'

if not os.path.exists(ARQ):
    print("Baixando o cerebro da IA (versao %d, ~10 MB), aguarde..." % VERSAO)
    urllib.request.urlretrieve(URL, ARQ + ".tmp")
    os.replace(ARQ + ".tmp", ARQ)

d = np.load(ARQ)
CFG = json.loads(str(d["config"]))
W = {}
for k in d.files:
    if k == "config" or k.endswith("__s"): continue
    if k.endswith("__q"):  # cerebro em int8: volta para numeros normais
        W[k[:-3]] = d[k].astype(np.float32) * d[k[:-3] + "__s"]
    else:
        W[k] = d[k].astype(np.float32)

def ln(x, w, b):
    m = x.mean(-1, keepdims=True); v = x.var(-1, keepdims=True)
    return (x - m) / np.sqrt(v + 1e-5) * w + b

def softmax(x):
    e = np.exp(x - x.max(-1, keepdims=True)); return e / e.sum(-1, keepdims=True)

# Pesos ja transpostos e organizados por camada (evita refazer isso a cada letra)
NL, NH, BS = CFG["n_layer"], CFG["n_head"], CFG["block_size"]
HD = CFG["n_embd"] // NH
CAM = []
for i in range(NL):
    p = "blocks.%d." % i
    CAM.append([np.ascontiguousarray(W[p + n]) if n.endswith("bias") or n.startswith("ln") else
                np.ascontiguousarray(W[p + n].T) for n in
                ("ln1.weight", "ln1.bias", "attn.qkv.weight", "attn.qkv.bias", "attn.proj.weight",
                 "attn.proj.bias", "ln2.weight", "ln2.bias", "mlp.0.weight", "mlp.0.bias",
                 "mlp.2.weight", "mlp.2.bias")])
EMB, POS = W["tok_emb.weight"], W["pos_emb.weight"]
EMB_T = np.ascontiguousarray(EMB.T)
LNF_W, LNF_B = W["ln_f.weight"], W["ln_f.bias"]
ESCALA = 1.0 / np.sqrt(HD)

class Cache:
    """Memoria (K, V) de tudo que a IA ja leu, reaproveitada entre mensagens."""
    def __init__(self):
        self.K = np.zeros((NL, NH, BS, HD), np.float32)
        self.V = np.zeros((NL, NH, BS, HD), np.float32)
        self.ids = []

def forward(ids, c):
    """Le os tokens novos (ids) continuando do que ja esta no cache c."""
    pos0, T = len(c.ids), len(ids)
    n = pos0 + T
    x = EMB[ids] + POS[pos0:n]
    mask = np.triu(np.full((T, n), -np.inf, np.float32), pos0 + 1) if T > 1 else None
    for i, (l1w, l1b, qkvw, qkvb, pw, pb, l2w, l2b, m0w, m0b, m2w, m2b) in enumerate(CAM):
        q, k, v = np.split(ln(x, l1w, l1b) @ qkvw + qkvb, 3, axis=-1)
        c.K[i, :, pos0:n] = k.reshape(T, NH, HD).transpose(1, 0, 2)
        c.V[i, :, pos0:n] = v.reshape(T, NH, HD).transpose(1, 0, 2)
        att = q.reshape(T, NH, HD).transpose(1, 0, 2) @ c.K[i, :, :n].transpose(0, 2, 1) * ESCALA
        if mask is not None: att = att + mask
        x = x + (softmax(att) @ c.V[i, :, :n]).transpose(1, 0, 2).reshape(T, -1) @ pw + pb
        h = ln(x, l2w, l2b) @ m0w + m0b
        h = 0.5 * h * (1 + np.tanh(0.7978845608 * (h + 0.044715 * h * h * h)))
        x = x + h @ m2w + m2b
    c.ids += list(ids)
    return ln(x[-1], LNF_W, LNF_B) @ EMB_T

MEM = Cache()
MAX_RESPOSTA = 120  # letras (respostas mais curtas = mais rapido)

def ler(ids):
    """Le o texto aproveitando o que ja foi lido antes (so processa a parte nova)."""
    global MEM
    igual = 0
    for a, b in zip(MEM.ids, ids):
        if a != b: break
        igual += 1
    if igual == len(ids):  # nada novo: precisa reler ao menos 1 token para ter a previsao
        igual -= 1
    if igual <= 0:
        MEM = Cache()
    else:
        MEM.ids = MEM.ids[:igual]
    return forward(ids[igual:], MEM)

import re
_OPS = {"+": "+", "mais": "+", "-": "-", "menos": "-", "x": "x", "*": "x", "vezes": "x", "×": "x",
        "/": "/", "÷": "/", "dividido por": "/", "divido por": "/", "dividido": "/"}
_NUM = r"(-?\d+(?:[.,]\d+)?)"
_RE_CONTA = re.compile(_NUM + r"\s*(dividido por|divido por|dividido|mais|menos|vezes|[-+x*/×÷])\s*" + _NUM, re.I)

def _fmt(v):
    if abs(v - round(v)) < 1e-9:
        return str(int(round(v)))
    return ("%.4f" % v).rstrip("0").replace(".", ",")

def calculadora(texto):
    """Se a mensagem for uma conta simples, devolve a resposta certa. Senão, None."""
    m = _RE_CONTA.search(texto.lower())
    if not m:
        return None
    resto = (texto.lower()[:m.start()] + texto.lower()[m.end():])
    if len(re.sub(r"[^a-zà-ú]", "", resto)) > 20:  # tem muita conversa junto: deixa a IA responder
        return None
    a, b = (float(x.replace(",", ".")) for x in (m.group(1), m.group(3)))
    op = _OPS[m.group(2).lower()]
    if op == "+": r = a + b
    elif op == "-": r = a - b
    elif op == "x": r = a * b
    elif b == 0: return "Não dá para dividir por zero."
    else: r = a / b
    return "%s %s %s = %s." % (_fmt(a), op, _fmt(b), _fmt(r))

def responder(msgs):
    conta = calculadora(msgs[-1]["content"]) if msgs and msgs[-1]["role"] == "user" else None
    if conta:
        yield conta
        return
    txt = "".join(("Usuário" if m["role"] == "user" else "IA") + ": " + m["content"].strip() + "\n" for m in msgs) + "IA:"
    ids = [STOI[c] for c in txt if c in STOI][-(BS - MAX_RESPOSTA):]
    rng = np.random.default_rng()
    lg = ler(ids)
    primeiro = True
    for _ in range(MAX_RESPOSTA):
        top = np.argpartition(lg, -20)[-20:]
        p = softmax(lg[top] / 0.5)
        t = int(top[rng.choice(20, p=p)])
        c = CHARS[t]
        if c == "\n": break
        lg = forward([t], MEM)
        if primeiro:
            primeiro = False
            if c == " ": continue
        yield c


class H(BaseHTTPRequestHandler):
    def do_GET(self):
        b = HTML.encode()
        self.send_response(200); self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
    def do_POST(self):
        try:
            r = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            print("Pergunta:", r["messages"][-1]["content"])
            resp = "".join(responder(r["messages"]))
            print("Resposta:", resp)
        except Exception as e:
            resp = "Erro: %r" % e
            print(resp)
        b = resp.encode()
        self.send_response(200); self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
    def log_message(self, *a): pass

if globals().get("MODO") == "terminal":
    # Conversa direto no Pydroid, sem navegador
    print("\nMini LLM pronto! Digite sua mensagem (ou 'sair').\n")
    hist = []
    while True:
        q = input("Você: ").strip()
        if not q:
            continue
        if q.lower() == "sair":
            break
        hist.append({"role": "user", "content": q})
        resp = "".join(responder(hist[-6:]))
        hist.append({"role": "assistant", "content": resp})
        print("IA:", resp, "\n")
else:
    print("Teste: Oi ->", "".join(responder([{"role": "user", "content": "Oi"}])))
    print("Pronto! Abra no navegador: localhost:8000")
    try: webbrowser.open("http://localhost:8000")
    except Exception: pass
    ThreadingHTTPServer(("127.0.0.1", 8000), H).serve_forever()
