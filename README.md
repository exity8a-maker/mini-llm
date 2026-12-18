# Mini LLM do zero

Um modelo de linguagem estilo GPT (Transformer decoder-only) escrito do zero em PyTorch,
com tokenizer próprio, pré-treino em português, fine-tuning para chat e servidor FastAPI com interface de chat.

## Estrutura
- `tokenizer.py`: tokenizer em nível de caractere
- `model.py`: Transformer (atenção causal multi-head, MLP, LayerNorm, geração com top-k)
- `train.py`: treino do zero ou fine-tuning (`--init`), com AdamW e avaliação train/val
- `server.py`: API FastAPI. `POST /chat` (conversa) e `POST /generate` (completar texto), com streaming
- `static/index.html`: interface de chat
- `data/baixar_livros.py`: baixa os 652 livros em português do Projeto Gutenberg e gera `data/biblioteca.txt` (128 milhões de caracteres)
- `data/machado.txt`: 7 romances de Machado de Assis (domínio público, Projeto Gutenberg)
- `data/make_chat.py`: gera `data/chat.txt`, diálogos sintéticos no formato `Usuário: … / IA: …`

## Como rodar
```bash
pip install -r requirements.txt
# 1) pré-treino: aprende português lendo 652 livros (~1h30 em CPU)
python data/baixar_livros.py
python train.py --data data/biblioteca.txt --out biblioteca.pt --steps 7000 --lr 6e-4 --layers 6 --embd 256 --heads 8
# 2) gera os diálogos e faz fine-tuning para chat
python data/make_chat.py
python train.py --init biblioteca.pt --data data/chat.txt --out chat.pt --steps 1500 --lr 3e-4
python export_numpy.py chat.pt chat.npz   # versão para o celular
# 3) sobe o servidor
uvicorn server:app --host 0.0.0.0 --port 8000
```
Abra http://localhost:8000. Modelos: `biblioteca.pt` (4,8M parâmetros, 652 livros) e `chat.pt` (chatbot). O antigo `machado.pt` usa `vocab_machado.json`.

## No celular (Pydroid 3) ou sem PyTorch
Versão leve só para conversar, usando apenas NumPy (`model_np.py` + `server_lite.py` + `chat.npz`).
1. No Pydroid 3: menu → **Pip** → instale `numpy`.
2. Copie a pasta do projeto para o celular (ou baixe o ZIP do GitHub e extraia).
3. Abra `server_lite.py` no Pydroid e aperte ▶. Depois abra http://localhost:8000 no navegador do celular.

Depois de treinar de novo no PC, atualize o arquivo leve: `python export_numpy.py chat.pt chat.npz`.

## API
```bash
curl -X POST localhost:8000/chat -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Quem escreveu Dom Casmurro?"}]}'
```

## Limitações e próximos passos
O bot responde bem a perguntas parecidas com as de `make_chat.py`, mas não sabe nada fora delas
(ex.: inventa a resposta para "capital do Japão") e erra contas. Para ensinar algo novo, adicione
em `PERGUNTAS` e refaça o passo 2. Para ir além: mais dados reais de diálogo, tokenizer BPE,
modelo maior em GPU e Docker para deploy.
