"""Ollama LLM client — prompt construction + (streaming) generation."""

import json
import time
from typing import Dict, Iterator, List

import httpx

from app.config import settings

PROMPT_TEMPLATE = """You are OmniSearch, a precise assistant that answers \
questions strictly using the provided context. If the answer is not contained \
in the context, say you don't have enough information — do not invent facts. \
Cite sources inline as [Source N] where helpful.

Context:
{context}

Question: {question}

Answer:"""


def build_prompt(question: str, chunks: List[Dict]) -> str:
    if chunks:
        context = "\n\n".join(
            f"[Source {i + 1}: {c.get('source', '?')} p.{c.get('page', '?')}]\n"
            f"{c.get('text', '')}"
            for i, c in enumerate(chunks)
        )
    else:
        context = "No relevant context was retrieved."
    return PROMPT_TEMPLATE.format(context=context, question=question)


# Generous read timeout: an 8B model can take minutes to cold-load into RAM on
# CPU-only hosts before the first token. `keep_alive` holds it warm afterwards.
_GEN_TIMEOUT = httpx.Timeout(connect=10.0, read=600.0, write=30.0, pool=30.0)
_KEEP_ALIVE = "30m"


# Curated guidance shown in the UI so users can pick the right model. Unknown
# models fall back to a generic entry derived from their name.
MODEL_CATALOG: dict[str, dict] = {
    "llama3.2:3b": {
        "label": "Llama 3.2 (3B)",
        "description": "Fast and responsive. Best for quick Q&A and snappy chat. "
        "Runs fully on the GPU on modest cards.",
        "tier": "fast",
        "est_load_seconds": 5,
    },
    "llama3:8b": {
        "label": "Llama 3 (8B)",
        "description": "Higher reasoning quality and richer, more nuanced answers. "
        "Slower, and needs more VRAM for full GPU acceleration.",
        "tier": "quality",
        "est_load_seconds": 40,
    },
    "qwen2.5:3b": {
        "label": "Qwen 2.5 (3B)",
        "description": "Fast, strong instruction-following and structured output. "
        "Good general-purpose alternative to Llama 3.2.",
        "tier": "fast",
        "est_load_seconds": 5,
    },
    "phi3:mini": {
        "label": "Phi-3 Mini (3.8B)",
        "description": "Compact but strong at reasoning for its size. Balanced "
        "speed and quality.",
        "tier": "balanced",
        "est_load_seconds": 8,
    },
}


def model_info(name: str) -> dict:
    """Catalog entry for a model, with a sensible fallback for unknown names."""
    meta = MODEL_CATALOG.get(name)
    if meta:
        return {"name": name, **meta}
    return {
        "name": name,
        "label": name,
        "description": "Locally installed model served via Ollama.",
        "tier": "balanced",
        "est_load_seconds": 15,
    }


def list_models() -> list[str]:
    """Names of models currently available in the Ollama instance."""
    with httpx.Client(timeout=10.0) as client:
        resp = client.get(f"{settings.ollama_url}/api/tags")
        resp.raise_for_status()
        return [m["name"] for m in resp.json().get("models", [])]


def warm_model(model: str) -> float:
    """Force Ollama to load a model into (V)RAM; return seconds elapsed.

    Used by the UI to preload on model switch and show a real load time.
    """
    start = time.perf_counter()
    with httpx.Client(timeout=_GEN_TIMEOUT) as client:
        resp = client.post(
            f"{settings.ollama_url}/api/generate",
            json={
                "model": model,
                "prompt": "ok",
                "stream": False,
                "keep_alive": _KEEP_ALIVE,
                "options": {"num_predict": 1},
            },
        )
        resp.raise_for_status()
    return time.perf_counter() - start


def generate(prompt: str, model: str | None = None) -> str:
    """Blocking, single-shot generation."""
    with httpx.Client(timeout=_GEN_TIMEOUT) as client:
        resp = client.post(
            f"{settings.ollama_url}/api/generate",
            json={
                "model": model or settings.ollama_model,
                "prompt": prompt,
                "stream": False,
                "keep_alive": _KEEP_ALIVE,
            },
        )
        resp.raise_for_status()
        return resp.json().get("response", "")


def stream_generate(prompt: str, model: str | None = None) -> Iterator[str]:
    """Yield response tokens as they are produced by Ollama."""
    with httpx.Client(timeout=None) as client:
        with client.stream(
            "POST",
            f"{settings.ollama_url}/api/generate",
            json={
                "model": model or settings.ollama_model,
                "prompt": prompt,
                "stream": True,
                "keep_alive": _KEEP_ALIVE,
            },
        ) as resp:
            resp.raise_for_status()
            for line in resp.iter_lines():
                if not line:
                    continue
                data = json.loads(line)
                token = data.get("response")
                if token:
                    yield token
                if data.get("done"):
                    break
