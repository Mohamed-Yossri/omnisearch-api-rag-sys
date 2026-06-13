"""Asynchronous ingestion pipeline (Celery worker).

extract (PyMuPDF) -> chunk -> embed (FastEmbed) -> index (Qdrant + PGVector).
Progress is reported via task state so the API /status endpoint can stream it
back to the UI.
"""

import os
import uuid
from typing import Dict, List

from app.celery_app import celery_app
from app.config import settings
from app.core.chunking import split_text
from app.core.embeddings import embed_texts
from app.core.pdf import extract_pages
from app.core.vector_stores.pgvector_store import PGVectorStore
from app.core.vector_stores.qdrant_store import QdrantStore

# Embed in batches to keep memory bounded on large documents.
EMBED_BATCH = 256


def _cleanup(path: str) -> None:
    try:
        os.remove(path)
    except OSError:
        pass


@celery_app.task(bind=True, name="ingest_document")
def ingest_document(self, file_path: str, filename: str) -> Dict:
    try:
        # 1. Extract -------------------------------------------------------
        self.update_state(state="PROGRESS", meta={"stage": "extracting", "progress": 10})
        pages = extract_pages(file_path)
        if not pages:
            raise ValueError("No extractable text found (scanned/empty PDF?).")

        # 2. Chunk ---------------------------------------------------------
        self.update_state(state="PROGRESS", meta={"stage": "chunking", "progress": 35})
        records: List[Dict] = []
        for page in pages:
            chunks = split_text(page["text"], settings.chunk_size, settings.chunk_overlap)
            for idx, chunk in enumerate(chunks):
                records.append(
                    {
                        "text": chunk,
                        "source": filename,
                        "page": page["page"],
                        "chunk_index": idx,
                    }
                )
        if not records:
            raise ValueError("Document produced no chunks.")

        # 3. Embed (batched) ----------------------------------------------
        self.update_state(
            state="PROGRESS",
            meta={"stage": "embedding", "progress": 60, "chunks": len(records)},
        )
        vectors: List[List[float]] = []
        for i in range(0, len(records), EMBED_BATCH):
            batch = records[i : i + EMBED_BATCH]
            vectors.extend(embed_texts([r["text"] for r in batch]))

        items = [
            {"id": str(uuid.uuid4()), "vector": vec, "task_id": self.request.id, **rec}
            for rec, vec in zip(records, vectors)
        ]

        # 4. Index ---------------------------------------------------------
        self.update_state(
            state="PROGRESS",
            meta={"stage": "indexing", "progress": 85, "chunks": len(items)},
        )
        qdrant = QdrantStore()
        qdrant.ensure_schema()
        qdrant.upsert(items)

        # PGVector is a secondary sink — its failure must not fail ingestion.
        pgvector_ok = True
        pgvector_error = None
        try:
            pg = PGVectorStore()
            pg.ensure_schema()
            pg.upsert(items)
        except Exception as exc:  # noqa: BLE001
            pgvector_ok = False
            pgvector_error = str(exc)

        _cleanup(file_path)

        result = {
            "stage": "completed",
            "progress": 100,
            "filename": filename,
            "pages": len(pages),
            "chunks": len(items),
            "qdrant": True,
            "pgvector": pgvector_ok,
        }
        if pgvector_error:
            result["pgvector_error"] = pgvector_error
        return result

    except Exception:
        # Always clean up the temp upload; re-raise so Celery records FAILURE
        # with the traceback (surfaced by /status).
        _cleanup(file_path)
        raise
