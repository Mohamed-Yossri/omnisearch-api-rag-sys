<div align="center">

# 🔎 OmniSearch

**A production-style, fully containerized RAG system — upload documents, ask questions, get answers grounded in your own data with cited sources.**

[![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Docker](https://img.shields.io/badge/Docker_Compose-2496ED?logo=docker&logoColor=white)](https://docs.docker.com/compose/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

</div>

OmniSearch is an asynchronous Retrieval-Augmented Generation (RAG) stack that
runs entirely on your own machine. Documents are processed in the background by
a task queue, embedded, and indexed into a vector database; questions are
answered by a local LLM over the retrieved context — with the source chunks
shown alongside every answer.

## ✨ Features

- **Non-blocking ingestion** — PDFs are processed by a Celery worker; the UI
  shows live progress while you keep working.
- **Grounded, cited answers** — responses stream token-by-token and include an
  expandable list of the exact source chunks used.
- **Switchable local LLMs** — pick a model from the UI with guidance on what
  each is best at; switching shows a live load indicator.
- **Document manager** — list and remove indexed documents from the sidebar.
- **Dual vector storage** — Qdrant as the primary store with PostgreSQL/pgvector
  kept in sync as a secondary sink.
- **Lightweight embeddings** — `all-MiniLM-L6-v2` via FastEmbed (ONNX), no
  PyTorch dependency.
- **GPU-ready** — automatic GPU acceleration when an NVIDIA GPU is available.
- **One-command stack** — everything orchestrated with Docker Compose.

## 🧱 Architecture

```
 Streamlit UI ──HTTP──► FastAPI ──┬─► Celery (Redis broker) ──► Worker
   (8501)                (8000)   │        ▲ status polling        │
                                  │        └────────────────────────┘
                                  │
              embed (FastEmbed/ONNX)  ┌──────────────────────────────┐
                                  ├──► Qdrant (primary vector store)
                                  ├──► Postgres + pgvector (secondary sink)
                                  └──► Ollama (local LLM inference)
```

| Service      | Stack                         | Role                          |
|--------------|-------------------------------|-------------------------------|
| `frontend`   | Streamlit                     | Chat UI + document manager    |
| `backend`    | FastAPI + Uvicorn             | REST API                      |
| `worker`     | Celery                        | Async ingestion pipeline      |
| `redis`      | Redis                         | Broker + result backend       |
| `qdrant`     | Qdrant                        | Primary vector database       |
| `postgres`   | PostgreSQL + pgvector         | Secondary vector sink         |
| `ollama`     | Ollama                        | Local LLM inference           |

## 🚀 Quick start

**Prerequisites:** [Docker](https://docs.docker.com/get-docker/) with Docker
Compose. (Optional) an NVIDIA GPU with the appropriate driver for acceleration.

```bash
git clone https://github.com/Mohamed-Yossri/omnisearch-api-rag-sys.git
cd omnisearch-api-rag-sys

# Optional: customise settings (a default config works out of the box)
cp .env.example .env

docker compose up -d --build
```

On first launch a one-shot `ollama-init` service pulls the default LLM, so the
initial start takes a few minutes. Watch it with:

```bash
docker compose logs -f ollama-init
```

Then open:

- **App:** http://localhost:8501
- **API docs:** http://localhost:8000/docs

Upload a PDF in the sidebar, wait for ingestion to finish, pick a model, and
start asking questions.

## 🧠 Models

OmniSearch serves any model available in Ollama and lets you switch at runtime.
The default is set by `OLLAMA_MODEL` in `.env`. To add another:

```bash
docker compose exec ollama ollama pull <model>   # e.g. qwen2.5:3b
```

It then appears in the UI dropdown automatically, with guidance on its speed
vs. quality trade-off. **Smaller models** (~3B) are fast and fit comfortably on
modest GPUs; **larger models** (~8B+) give higher-quality answers but need more
VRAM for full GPU acceleration (otherwise they partially offload to CPU).

> Only one model is resident at a time — switching reloads it, which the UI
> surfaces with a load indicator.

## ⚡ GPU acceleration

The `ollama` service requests an NVIDIA GPU in `docker-compose.yml`:

```yaml
deploy:
  resources:
    reservations:
      devices:
        - driver: nvidia
          count: all
          capabilities: [gpu]
```

This requires an NVIDIA GPU + driver and the NVIDIA Container Toolkit (bundled
with Docker Desktop on the WSL2 backend). Verify it's active:

```bash
docker exec omni-ollama nvidia-smi -L
docker logs omni-ollama | grep -i cuda      # should show "library=CUDA"
```

**No GPU?** Remove the `deploy:` block from the `ollama` service and it runs on
CPU (slower, but fully functional).

## 🔌 API

| Method | Path                 | Description                                       |
|--------|----------------------|---------------------------------------------------|
| POST   | `/upload`            | Upload a PDF → `{task_id, status}`                |
| GET    | `/status/{task_id}`  | Ingestion progress (PENDING/PROGRESS/SUCCESS/FAILURE) |
| POST   | `/search`            | `{query, top_k}` → matching chunks                |
| POST   | `/ask`               | `{query, top_k, model?}` → `{answer, sources, model}` |
| POST   | `/ask/stream`        | Same, streamed as NDJSON (used by the UI)         |
| GET    | `/models`            | Available LLMs with selection guidance + default  |
| POST   | `/models/load`       | Preload a model; returns load time                |
| GET    | `/documents`         | List indexed documents + chunk counts             |
| DELETE | `/documents?source=` | Remove a document from both vector stores         |
| GET    | `/health`            | Liveness check                                    |

```bash
curl -F "file=@paper.pdf" http://localhost:8000/upload
curl -s -X POST http://localhost:8000/ask \
     -H "Content-Type: application/json" \
     -d '{"query":"What is the main contribution?","top_k":3}'
```

## ⚙️ Configuration

All settings have sensible defaults and can be overridden in `.env`
(see [`.env.example`](.env.example)):

| Variable | Default | Description |
|----------|---------|-------------|
| `OLLAMA_MODEL` | `llama3.2:3b` | Default LLM |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Embedding model |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `800` / `120` | Recursive chunking |
| `DEFAULT_TOP_K` | `3` | Retrieved chunks per query |
| `QDRANT_COLLECTION` | `omnisearch` | Qdrant collection name |

## 🛠️ Development

```bash
make up          # build + start the stack
make logs        # tail logs
make ps          # service status
make pull-model MODEL=qwen2.5:3b
make down        # stop & remove containers (keeps data + models)
make clean       # also remove dangling images
```

Data and models live in Docker volumes and persist across restarts. Use
`docker compose down` to stop without losing them — **`docker compose down -v`
deletes the volumes** (and re-downloads the models on next start).

## 📂 Project layout

```
backend/        FastAPI app, Celery tasks, embeddings, vector stores, LLM client
frontend/       Streamlit UI
docker-compose.yml
```

## 📝 License

[MIT](LICENSE)
