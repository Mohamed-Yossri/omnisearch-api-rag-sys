"""Embedding generation via FastEmbed (ONNX runtime).

Uses the exact ``all-MiniLM-L6-v2`` model (384-dim) but runs it through a
quantized ONNX graph — no PyTorch dependency. The model (~90 MB) is downloaded
once on first use into ``MODEL_CACHE_DIR`` (a persisted Docker volume).
"""

from functools import lru_cache
from typing import List

from fastembed import TextEmbedding

from app.config import settings


@lru_cache(maxsize=1)
def _model() -> TextEmbedding:
    return TextEmbedding(
        model_name=settings.embedding_model,
        cache_dir=settings.model_cache_dir,
    )


def warm_up() -> None:
    """Force model load/download at process startup."""
    _ = list(_model().embed(["warm up"]))


def embed_texts(texts: List[str]) -> List[List[float]]:
    """Embed a batch of texts. FastEmbed batches internally and yields arrays."""
    if not texts:
        return []
    return [vec.tolist() for vec in _model().embed(texts)]


def embed_query(text: str) -> List[float]:
    return next(iter(_model().embed([text]))).tolist()
