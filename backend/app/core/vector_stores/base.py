"""Vector store abstraction so Qdrant / PGVector are interchangeable."""

from abc import ABC, abstractmethod
from typing import Any, Dict, List


class VectorStore(ABC):
    @abstractmethod
    def ensure_schema(self) -> None:
        """Create the collection/table if it does not yet exist (idempotent)."""

    @abstractmethod
    def upsert(self, items: List[Dict[str, Any]]) -> None:
        """Persist items. Each item: id, vector, text, source, page,
        chunk_index, task_id."""

    @abstractmethod
    def search(self, vector: List[float], top_k: int) -> List[Dict[str, Any]]:
        """Return top_k matches as dicts: text, score, source, page,
        chunk_index."""
