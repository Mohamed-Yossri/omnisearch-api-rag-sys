"""PostgreSQL + pgvector store — a parallel sink alongside Qdrant.

Kept in sync on ingest; can serve retrieval on its own (cosine distance via
the ``<=>`` operator). Useful for SQL-side analytics / as a fallback.
"""

from typing import Any, Dict, List

import numpy as np
import psycopg2
from pgvector.psycopg2 import register_vector
from psycopg2.extras import execute_values

from app.config import settings
from app.core.vector_stores.base import VectorStore


def _vec(values: List[float]) -> np.ndarray:
    return np.asarray(values, dtype=np.float32)


class PGVectorStore(VectorStore):
    def _raw_connect(self):
        return psycopg2.connect(settings.postgres_dsn)

    def _connect(self):
        # register_vector requires the `vector` type to already exist, so this
        # must only be called after ensure_schema() has created the extension.
        conn = self._raw_connect()
        register_vector(conn)
        return conn

    def ensure_schema(self) -> None:
        conn = self._raw_connect()
        try:
            with conn.cursor() as cur:
                cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
                conn.commit()
                cur.execute(
                    f"""
                    CREATE TABLE IF NOT EXISTS chunks (
                        id          UUID PRIMARY KEY,
                        task_id     TEXT,
                        source      TEXT,
                        page        INTEGER,
                        chunk_index INTEGER,
                        text        TEXT,
                        embedding   vector({settings.embedding_dim})
                    );
                    """
                )
                conn.commit()
        finally:
            conn.close()

    def upsert(self, items: List[Dict[str, Any]]) -> None:
        if not items:
            return
        rows = [
            (
                item["id"],
                item.get("task_id"),
                item.get("source"),
                item.get("page"),
                item.get("chunk_index"),
                item.get("text"),
                _vec(item["vector"]),
            )
            for item in items
        ]
        conn = self._connect()
        try:
            with conn.cursor() as cur:
                execute_values(
                    cur,
                    """
                    INSERT INTO chunks
                        (id, task_id, source, page, chunk_index, text, embedding)
                    VALUES %s
                    ON CONFLICT (id) DO NOTHING
                    """,
                    rows,
                    template="(%s, %s, %s, %s, %s, %s, %s)",
                )
                conn.commit()
        finally:
            conn.close()

    def list_sources(self) -> List[Dict[str, Any]]:
        """All indexed documents with their chunk counts."""
        conn = self._connect()
        try:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT source, count(*) FROM chunks " "GROUP BY source ORDER BY source"
                )
                return [{"source": r[0], "chunks": r[1]} for r in cur.fetchall()]
        finally:
            conn.close()

    def delete_source(self, source: str) -> int:
        """Delete all chunks for a document; returns the number removed."""
        conn = self._connect()
        try:
            with conn.cursor() as cur:
                cur.execute("DELETE FROM chunks WHERE source = %s", (source,))
                conn.commit()
                return cur.rowcount
        finally:
            conn.close()

    def search(self, vector: List[float], top_k: int) -> List[Dict[str, Any]]:
        q = _vec(vector)
        conn = self._connect()
        try:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT text, source, page, chunk_index,
                           1 - (embedding <=> %s) AS score
                    FROM chunks
                    ORDER BY embedding <=> %s
                    LIMIT %s
                    """,
                    (q, q, top_k),
                )
                return [
                    {
                        "text": r[0],
                        "source": r[1],
                        "page": r[2],
                        "chunk_index": r[3],
                        "score": float(r[4]),
                    }
                    for r in cur.fetchall()
                ]
        finally:
            conn.close()
