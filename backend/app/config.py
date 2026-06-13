"""Central configuration. All values are overridable via environment / .env."""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # `protected_namespaces=()` silences pydantic warnings about fields that
    # start with "model_" (model_cache_dir, etc.).
    model_config = SettingsConfigDict(env_file=".env", extra="ignore", protected_namespaces=())

    # --- Redis / Celery ---
    celery_broker_url: str = "redis://redis:6379/0"
    celery_result_backend: str = "redis://redis:6379/1"

    # --- Qdrant (primary vector store) ---
    qdrant_url: str = "http://qdrant:6333"
    qdrant_collection: str = "omnisearch"

    # --- PostgreSQL / PGVector (secondary sink) ---
    postgres_host: str = "postgres"
    postgres_port: int = 5432
    postgres_db: str = "omnisearch"
    postgres_user: str = "omnisearch"
    postgres_password: str = "omnisearch"

    # --- Ollama (local LLM inference) ---
    ollama_url: str = "http://ollama:11434"
    ollama_model: str = "llama3.2:3b"

    # --- Embeddings ---
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_dim: int = 384
    model_cache_dir: str = "/data/models"

    # --- Chunking ---
    chunk_size: int = 800
    chunk_overlap: int = 120

    # --- Storage / Retrieval ---
    upload_dir: str = "/data/uploads"
    default_top_k: int = 3

    @property
    def postgres_dsn(self) -> str:
        return (
            f"host={self.postgres_host} port={self.postgres_port} "
            f"dbname={self.postgres_db} user={self.postgres_user} "
            f"password={self.postgres_password}"
        )


settings = Settings()
