import uuid

from pydantic import BaseModel, Field


class Query(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    content: str
    topic_query: str | None = None
