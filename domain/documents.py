from __future__ import annotations

from datetime import date, datetime
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field

from domain.types import DataCategory


def _normalize_for_mongo(value: Any) -> Any:
    if isinstance(value, datetime):
        return value
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, list):
        return [_normalize_for_mongo(item) for item in value]
    if isinstance(value, dict):
        return {key: _normalize_for_mongo(item) for key, item in value.items()}
    return value


class SourceDocument(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid4()))
    collection_name: DataCategory
    title: str
    content: str
    summary: str | None = None
    published_at: datetime | None = None
    source: str
    source_domain: str
    link: str
    platform: str
    topic_query: str
    tags: list[str] = Field(default_factory=list)
    content_kind: str = "general"
    is_ai_related: bool = False
    ai_relevance_score: float = 0.0
    ai_topics: list[str] = Field(default_factory=list)
    ai_keywords: list[str] = Field(default_factory=list)
    has_job_signal: bool = False
    job_roles: list[str] = Field(default_factory=list)
    hiring_signal_score: float = 0.0
    created_by_user_id: str
    created_by_user_name: str
    raw_metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime | None = None
    updated_at: datetime | None = None

    @classmethod
    def from_mongo(cls, payload: dict[str, Any], collection_name: DataCategory | None = None) -> "SourceDocument":
        normalized = dict(payload)
        normalized.pop("_id", None)
        if collection_name is not None:
            normalized["collection_name"] = collection_name
        elif "collection_name" in normalized:
            normalized["collection_name"] = DataCategory(normalized["collection_name"])

        return cls(**normalized)

    def to_mongo_document(self) -> dict[str, Any]:
        payload = self.model_dump(mode="python")
        payload["collection_name"] = self.collection_name.value
        return _normalize_for_mongo(payload)

    def build_searchable_text(self) -> str:
        blocks = [
            f"Title: {self.title}" if self.title else None,
            f"Summary: {self.summary}" if self.summary else None,
            f"Source: {self.source}" if self.source else None,
            f"Domain: {self.source_domain}" if self.source_domain else None,
            f"Topic Query: {self.topic_query}" if self.topic_query else None,
            f"Tags: {', '.join(self.tags)}" if self.tags else None,
            f"AI Topics: {', '.join(self.ai_topics)}" if self.ai_topics else None,
            f"AI Keywords: {', '.join(self.ai_keywords)}" if self.ai_keywords else None,
            self.content,
        ]
        return "\n\n".join(block.strip() for block in blocks if block and block.strip())
