"""Pydantic request/response schemas shared across the API surface."""

from typing import List, Optional

from pydantic import BaseModel, Field


class UploadResponse(BaseModel):
    task_id: str
    status: str = "processing"
    filename: str


class StatusResponse(BaseModel):
    task_id: str
    status: str  # PENDING | PROGRESS | SUCCESS | FAILURE
    stage: Optional[str] = None
    progress: Optional[int] = None
    detail: Optional[str] = None
    error: Optional[str] = None


class Chunk(BaseModel):
    text: str
    score: float = 0.0
    source: str = ""
    page: Optional[int] = None
    chunk_index: Optional[int] = None


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: int = Field(default=3, ge=1, le=20)


class SearchResponse(BaseModel):
    query: str
    results: List[Chunk]


class AskRequest(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: int = Field(default=3, ge=1, le=20)
    # Optional per-request model override; falls back to the configured default.
    model: Optional[str] = None


class AskResponse(BaseModel):
    query: str
    answer: str
    sources: List[Chunk]
    model: str


class ModelInfo(BaseModel):
    name: str
    label: str
    description: str
    tier: str  # "fast" | "balanced" | "quality"
    est_load_seconds: int
    is_default: bool = False


class ModelsResponse(BaseModel):
    models: List[ModelInfo]
    default: str


class LoadModelRequest(BaseModel):
    model: str


class LoadModelResponse(BaseModel):
    model: str
    load_seconds: float


class DocumentInfo(BaseModel):
    source: str
    chunks: int


class DocumentsResponse(BaseModel):
    documents: List[DocumentInfo]
