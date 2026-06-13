"""Recursive character text splitter with overlap.

A dependency-free implementation of the well-known recursive splitting
strategy: try to break on the most semantic separator that fits, falling back
to finer-grained separators, then greedily merge the resulting pieces into
windows of <= ``chunk_size`` characters with ``chunk_overlap`` carried over
between adjacent chunks.
"""

from typing import List, Optional

# Ordered from most-semantic to least-semantic boundaries.
DEFAULT_SEPARATORS = ["\n\n", "\n", ". ", "? ", "! ", "; ", ", ", " ", ""]


def split_text(
    text: str,
    chunk_size: int = 800,
    chunk_overlap: Optional[int] = None,
    separators: Optional[List[str]] = None,
) -> List[str]:
    """Split ``text`` into overlapping chunks.

    When ``chunk_overlap`` is None it is derived dynamically as 15% of the
    chunk size, which keeps continuity proportional to chunk length.
    """
    if not text or not text.strip():
        return []
    if chunk_overlap is None:
        chunk_overlap = max(0, int(chunk_size * 0.15))
    chunk_overlap = min(chunk_overlap, chunk_size - 1)
    separators = separators or DEFAULT_SEPARATORS
    return [c for c in _split(text, separators, chunk_size, chunk_overlap) if c.strip()]


def _join(docs: List[str], separator: str) -> Optional[str]:
    text = separator.join(docs).strip()
    return text or None


def _merge_splits(
    splits: List[str], separator: str, chunk_size: int, chunk_overlap: int
) -> List[str]:
    """Greedily merge small splits into chunks, carrying overlap forward."""
    sep_len = len(separator)
    chunks: List[str] = []
    current: List[str] = []
    total = 0

    for piece in splits:
        piece_len = len(piece)
        addition = piece_len + (sep_len if current else 0)
        if total + addition > chunk_size and current:
            merged = _join(current, separator)
            if merged is not None:
                chunks.append(merged)
            # Drop leading pieces until we're back under the overlap budget
            # (and the incoming piece fits).
            while current and (
                total > chunk_overlap or (total + addition > chunk_size and total > 0)
            ):
                total -= len(current[0]) + (sep_len if len(current) > 1 else 0)
                current.pop(0)
        current.append(piece)
        total += piece_len + (sep_len if len(current) > 1 else 0)

    merged = _join(current, separator)
    if merged is not None:
        chunks.append(merged)
    return chunks


def _split(text: str, separators: List[str], chunk_size: int, chunk_overlap: int) -> List[str]:
    final: List[str] = []

    # Pick the first separator that actually occurs in the text.
    separator = separators[-1]
    remaining: List[str] = []
    for i, sep in enumerate(separators):
        if sep == "":
            separator = sep
            break
        if sep in text:
            separator = sep
            remaining = separators[i + 1 :]
            break

    splits = list(text) if separator == "" else text.split(separator)
    splits = [s for s in splits if s != ""]

    good: List[str] = []
    for s in splits:
        if len(s) < chunk_size:
            good.append(s)
        else:
            if good:
                final.extend(_merge_splits(good, separator, chunk_size, chunk_overlap))
                good = []
            if not remaining:
                final.append(s)  # cannot split further; emit oversized piece
            else:
                final.extend(_split(s, remaining, chunk_size, chunk_overlap))
    if good:
        final.extend(_merge_splits(good, separator, chunk_size, chunk_overlap))
    return final
