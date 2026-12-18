"""Servidor leve: só precisa de NumPy (funciona no Pydroid 3 / celular).

Uso: python server_lite.py   e abra http://localhost:8000
"""
import json
import os
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from model_np import GPTNumpy
from tokenizer import CharTokenizer

try:  # no Pydroid, __file__ pode não existir; nesse caso usa a pasta atual
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
except NameError:
    pass
tok = CharTokenizer.load("vocab.json")
model = GPTNumpy("chat.npz")
PORT = 8000


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path in ("/", "/index.html"):
            body = open("static/index.html", "rb").read()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_error(404)

    def do_POST(self):
        if self.path != "/chat":
            return self.send_error(404)
        r = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        prompt = "".join(
            f"{'Usuário' if m['role'] == 'user' else 'IA'}: {m['content'].strip()}\n"
            for m in r["messages"]) + "IA:"
        ids = tok.encode(prompt)[-model.cfg["block_size"]:]
        self.send_response(200)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        first = True
        for t in model.generate(ids, 200, r.get("temperature", 0.5), r.get("top_k", 20)):
            ch = tok.decode([t])
            if ch == "\n":
                break
            if first:
                first = False
                if ch == " ":
                    continue
            data = ch.encode()
            self.wfile.write(f"{len(data):X}\r\n".encode() + data + b"\r\n")
            self.wfile.flush()
        self.wfile.write(b"0\r\n\r\n")

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    print(f"Mini LLM rodando em http://localhost:{PORT}  (Ctrl+C para parar)")
    try:
        webbrowser.open(f"http://localhost:{PORT}")
    except Exception:
        pass
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
