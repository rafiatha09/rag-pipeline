from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field

from domain.types import DataCategory


class DocumentChunk(BaseModel):
    id: str
    document_id: str
    collection_name: DataCategory
    chunk_index: int
    content: str
    title: str
    link: str
    source: str
    source_domain: str
    platform: str
    topic_query: str
    created_by_user_id: str
    created_by_user_name: str
    published_at: datetime | None = None
    tags: list[str] = Field(default_factory=list)
    ai_topics: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
