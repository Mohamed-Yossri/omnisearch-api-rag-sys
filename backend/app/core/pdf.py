"""PDF text extraction via PyMuPDF (fitz)."""

from typing import Dict, List

import fitz  # PyMuPDF


def extract_pages(path: str) -> List[Dict]:
    """Return a list of {"page": 1-based int, "text": str} for pages with text.

    Empty / image-only pages are skipped so they don't pollute the index.
    """
    doc = fitz.open(path)
    try:
        pages: List[Dict] = []
        for i, page in enumerate(doc):
            text = page.get_text("text") or ""
            if text.strip():
                pages.append({"page": i + 1, "text": text})
        return pages
    finally:
        doc.close()
