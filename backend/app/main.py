"""FastAPI surface for OmniSearch: upload, status, search, ask (+ streaming)."""

import json
import os
import uuid
from contextlib import asynccontextmanager

from celery.result import AsyncResult
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from app.celery_app import celery_app
from app.config import settings
from app.core.embeddings import embed_query, warm_up
from app.core.llm import (
    build_prompt,
    generate,
    list_models,
    model_info,
    stream_generate,
    warm_model,
)
from app.core.vector_stores.pgvector_store import PGVectorStore
from app.core.vector_stores.qdrant_store import QdrantStore
from app.models import (
    AskRequest,
    AskResponse,
    Chunk,
    DocumentInfo,
    DocumentsResponse,
    LoadModelRequest,
    LoadModelResponse,
    ModelInfo,
    ModelsResponse,
    SearchRequest,
    SearchResponse,
    StatusResponse,
    UploadResponse,
)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    os.makedirs(settings.upload_dir, exist_ok=True)
    # Best-effort warm-up; never block API startup on transient deps.
    try:
        QdrantStore().ensure_schema()
    except Exception:  # noqa: BLE001
        pass
    try:
        warm_up()
    except Exception:  # noqa: BLE001
        pass
    yield


app = FastAPI(title="OmniSearch API", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/models", response_model=ModelsResponse)
def models():
    """LLMs available in Ollama, each with selection guidance + the default."""
    try:
        available = list_models()
    except Exception:  # noqa: BLE001 - Ollama may be momentarily unavailable
        available = []
    if settings.ollama_model not in available:
        available = [settings.ollama_model] + available
    infos = [
        ModelInfo(**model_info(name), is_default=(name == settings.ollama_model))
        for name in available
    ]
    return ModelsResponse(models=infos, default=settings.ollama_model)


@app.post("/models/load", response_model=LoadModelResponse)
def load_model(req: LoadModelRequest):
    """Preload a model into (V)RAM so the UI can show a real load time."""
    try:
        seconds = warm_model(req.model)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=502, detail=f"Failed to load model: {exc}")
    return LoadModelResponse(model=req.model, load_seconds=round(seconds, 1))


@app.get("/documents", response_model=DocumentsResponse)
def documents():
    """List indexed documents with their chunk counts."""
    try:
        pg = PGVectorStore()
        pg.ensure_schema()
        docs = pg.list_sources()
    except Exception:  # noqa: BLE001
        docs = []
    return DocumentsResponse(documents=[DocumentInfo(**d) for d in docs])


@app.delete("/documents")
def delete_document(source: str):
    """Remove a document and all its chunks from both vector stores."""
    try:
        QdrantStore().delete_source(source)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=502, detail=f"Qdrant delete failed: {exc}")
    try:
        pg = PGVectorStore()
        pg.ensure_schema()
        pg.delete_source(source)
    except Exception:  # noqa: BLE001 - secondary sink; best effort
        pass
    return {"source": source, "deleted": True}


@app.post("/upload", response_model=UploadResponse)
async def upload(file: UploadFile = File(...)):
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    dest = os.path.join(settings.upload_dir, f"{uuid.uuid4()}_{file.filename}")
    try:
        content = await file.read()
        if not content:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")
        with open(dest, "wb") as fh:
            fh.write(content)
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"Failed to save file: {exc}")

    # Dispatch by name to keep the API decoupled from task imports.
    task = celery_app.send_task("ingest_document", args=[dest, file.filename])
    return UploadResponse(task_id=task.id, status="processing", filename=file.filename)


@app.get("/status/{task_id}", response_model=StatusResponse)
def status(task_id: str):
    res = AsyncResult(task_id, app=celery_app)
    state = res.state
    info = res.info if isinstance(res.info, dict) else {}
    resp = StatusResponse(task_id=task_id, status=state)

    if state == "PENDING":
        resp.stage, resp.progress = "pending", 0
    elif state == "PROGRESS":
        resp.stage = info.get("stage")
        resp.progress = info.get("progress")
        if info.get("chunks"):
            resp.detail = f"{info['chunks']} chunks"
    elif state == "SUCCESS":
        result = res.result or {}
        resp.stage, resp.progress = "completed", 100
        resp.detail = (
            f"Indexed {result.get('chunks', '?')} chunks " f"from {result.get('pages', '?')} pages"
        )
        if result.get("pgvector") is False:
            resp.detail += " (PGVector sink failed; Qdrant OK)"
    elif state == "FAILURE":
        resp.stage = "failed"
        resp.error = str(res.result)
    return resp


@app.post("/search", response_model=SearchResponse)
def search(req: SearchRequest):
    vector = embed_query(req.query)
    hits = QdrantStore().search(vector, req.top_k)
    return SearchResponse(query=req.query, results=[Chunk(**h) for h in hits])


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    model = req.model or settings.ollama_model
    vector = embed_query(req.query)
    hits = QdrantStore().search(vector, req.top_k)
    try:
        answer = generate(build_prompt(req.query, hits), model=model)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=502, detail=f"LLM error: {exc}")
    return AskResponse(
        query=req.query,
        answer=answer,
        sources=[Chunk(**h) for h in hits],
        model=model,
    )


@app.post("/ask/stream")
def ask_stream(req: AskRequest):
    """NDJSON stream: one {"type":"sources"} line, then {"type":"token"} lines,
    finishing with {"type":"done"} (or {"type":"error"})."""
    model = req.model or settings.ollama_model
    vector = embed_query(req.query)
    hits = QdrantStore().search(vector, req.top_k)
    prompt = build_prompt(req.query, hits)

    def event_stream():
        yield json.dumps({"type": "sources", "data": hits, "model": model}) + "\n"
        try:
            for token in stream_generate(prompt, model=model):
                yield json.dumps({"type": "token", "data": token}) + "\n"
            yield json.dumps({"type": "done"}) + "\n"
        except Exception as exc:  # noqa: BLE001
            yield json.dumps({"type": "error", "data": str(exc)}) + "\n"

    return StreamingResponse(event_stream(), media_type="application/x-ndjson")
