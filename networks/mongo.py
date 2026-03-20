from __future__ import annotations

from collections.abc import Iterable

from domain.documents import SourceDocument
from domain.exceptions import ImproperlyConfigured
from domain.types import DataCategory
from settings import settings

try:
    from pymongo import ASCENDING, DESCENDING, MongoClient
except ImportError as exc:  # pragma: no cover
    MongoClient = None
    _PYMONGO_IMPORT_ERROR = exc
else:
    _PYMONGO_IMPORT_ERROR = None


class MongoWarehouse:
    def __init__(self, mongodb_uri: str | None = None, database_name: str | None = None) -> None:
        if MongoClient is None:
            raise ImproperlyConfigured(
                "pymongo is required to query MongoDB. Install dependencies from requirements.txt."
            ) from _PYMONGO_IMPORT_ERROR

        self.client = MongoClient(mongodb_uri or settings.MONGODB_URI)
        self.db = self.client[database_name or settings.MONGODB_DATABASE]

    def ensure_indexes(self) -> None:
        # These indexes keep ETL writes idempotent and make topic/user lookups cheaper.
        for collection_name in DataCategory.source_categories():
            collection = self.db[collection_name.value]
            collection.create_index([("id", ASCENDING)], unique=True)
            collection.create_index([("link", ASCENDING)], unique=True)
            collection.create_index([("topic_query", ASCENDING)])
            collection.create_index([("created_by_user_name", ASCENDING)])
            collection.create_index([("updated_at", DESCENDING)])

    def insert_documents(self, documents: list[SourceDocument]) -> bool:
        try:
            for document in documents:
                payload = document.to_mongo_document()
                # Upsert lets us re-run local ingestion without creating duplicate source rows.
                self.db[document.collection_name.value].update_one({"id": document.id}, {"$set": payload}, upsert=True)
        except Exception:
            return False

        return True

    def source_collections(self, collection_names: Iterable[DataCategory] | None = None) -> tuple[DataCategory, ...]:
        if collection_names is None:
            return DataCategory.source_categories()
        return tuple(collection_names)

    def find_source_documents(
        self,
        collection_names: Iterable[DataCategory] | None = None,
        created_by_user_names: list[str] | None = None,
        topic_query: str | None = None,
        limit: int | None = None,
    ) -> list[SourceDocument]:
        filters: dict[str, object] = {}
        if created_by_user_names:
            filters["created_by_user_name"] = {"$in": created_by_user_names}
        if topic_query:
            filters["topic_query"] = topic_query

        documents: list[SourceDocument] = []
        remaining = limit
        for collection_name in self.source_collections(collection_names):
            # We read across source collections and merge the results into one logical corpus.
            cursor = self.db[collection_name.value].find(filters).sort("updated_at", DESCENDING)
            if remaining is not None:
                cursor = cursor.limit(remaining)

            for payload in cursor:
                documents.append(SourceDocument.from_mongo(dict(payload), collection_name=collection_name))

            if remaining is not None:
                remaining = limit - len(documents)
                if remaining <= 0:
                    break

        return documents
