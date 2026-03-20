from __future__ import annotations

from typing import Any

from pydantic import Field

from domain.types import DataCategory
from domain.vector import QdrantVectorDocument


class EmbeddedChunk(QdrantVectorDocument):
    document_id: str
    collection_name: DataCategory
    chunk_index: int
    content: str
    # Retrieved points may omit vectors because we query Qdrant with `with_vectors=False`.
    embedding: list[float] | None = None
    title: str
    link: str
    source: str
    source_domain: str
    platform: str
    topic_query: str
    created_by_user_id: str
    created_by_user_name: str
    published_at: str | None = None
    tags: list[str] = Field(default_factory=list)
    ai_topics: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
    score: float | None = None
