"""Qdrant vector store — the primary retrieval backend."""

import time
from typing import Any, Dict, List

from qdrant_client import QdrantClient
from qdrant_client.http import models as qm

from app.config import settings
from app.core.vector_stores.base import VectorStore

_PAYLOAD_KEYS = ("text", "source", "page", "chunk_index", "task_id")


def _with_retry(fn, attempts: int = 5, delay: float = 2.0):
    """Qdrant has no healthcheck in compose; retry transient startup errors."""
    last = None
    for i in range(attempts):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001 - surface after retries
            last = exc
            time.sleep(delay * (i + 1))
    raise last


class QdrantStore(VectorStore):
    def __init__(self) -> None:
        self.client = QdrantClient(url=settings.qdrant_url, timeout=30.0)
        self.collection = settings.qdrant_collection

    def ensure_schema(self) -> None:
        def _ensure():
            existing = {c.name for c in self.client.get_collections().collections}
            if self.collection not in existing:
                self.client.create_collection(
                    collection_name=self.collection,
                    vectors_config=qm.VectorParams(
                        size=settings.embedding_dim,
                        distance=qm.Distance.COSINE,
                    ),
                )

        _with_retry(_ensure)

    def upsert(self, items: List[Dict[str, Any]]) -> None:
        points = [
            qm.PointStruct(
                id=item["id"],
                vector=item["vector"],
                payload={k: item[k] for k in _PAYLOAD_KEYS if k in item},
            )
            for item in items
        ]
        if points:
            self.client.upsert(collection_name=self.collection, points=points)

    def delete_source(self, source: str) -> None:
        """Remove all points belonging to a given document (by filename)."""
        self.client.delete(
            collection_name=self.collection,
            points_selector=qm.Filter(
                must=[qm.FieldCondition(key="source", match=qm.MatchValue(value=source))]
            ),
        )

    def search(self, vector: List[float], top_k: int) -> List[Dict[str, Any]]:
        result = self.client.query_points(
            collection_name=self.collection,
            query=vector,
            limit=top_k,
            with_payload=True,
        )
        hits = []
        for point in result.points:
            payload = point.payload or {}
            hits.append(
                {
                    "text": payload.get("text", ""),
                    "score": float(point.score),
                    "source": payload.get("source", ""),
                    "page": payload.get("page"),
                    "chunk_index": payload.get("chunk_index"),
                }
            )
        return hits
