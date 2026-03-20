from __future__ import annotations

import uuid
from abc import ABC
from typing import Any, Type, TypeVar

from pydantic import BaseModel, Field
from qdrant_client.models import PointStruct

T = TypeVar("T", bound="QdrantVectorDocument")


class QdrantVectorDocument(BaseModel, ABC):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))

    @classmethod
    def from_point(cls: Type[T], point: Any) -> T:
        payload = dict(getattr(point, "payload", {}) or {})
        payload["id"] = str(point.id)

        vector = getattr(point, "vector", None)
        if vector is not None:
            payload["embedding"] = vector

        score = getattr(point, "score", None)
        if score is not None:
            payload["score"] = score

        return cls(**payload)

    def to_point(self) -> PointStruct:
        payload = self.model_dump(mode="json")
        vector = payload.pop("embedding")
        if vector is None:
            raise ValueError("Embedding is required before storing a point in Qdrant.")
        point_id = payload.pop("id")
        return PointStruct(id=point_id, vector=vector, payload=payload)
