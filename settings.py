from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    MONGODB_URI: str = "mongodb://localhost:27017"
    MONGODB_DATABASE: str = "market_intelligence"

    VERTEX_AI_API_KEY: str | None = None
    VERTEX_AI_PROJECT_ID: str | None = None
    VERTEX_AI_LOCATION: str = "us-central1"
    VERTEX_AI_GENERATION_MODEL: str | None = None

    HUGGINGFACE_EMBEDDING_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"
    HUGGINGFACE_EMBEDDING_DEVICE: str = "cpu"
    HUGGINGFACE_NORMALIZE_EMBEDDINGS: bool = True

    USE_QDRANT_CLOUD: bool = False
    QDRANT_DATABASE_HOST: str = "localhost"
    QDRANT_DATABASE_PORT: int = 6333
    QDRANT_CLOUD_URL: str | None = None
    QDRANT_APIKEY: str | None = None
    QDRANT_COLLECTION_NAME: str = "market_intelligence_chunks"

    RAG_TOP_K: int = 5
    RAG_SEARCH_CANDIDATE_LIMIT: int = 20
    RAG_PROMPT_MAX_CONTEXT_CHARS: int = 12000
    RAG_DEFAULT_INDEX_LIMIT: int = 500

    AI_MIN_RELEVANCE_SCORE: float = 0.05


settings = Settings()
