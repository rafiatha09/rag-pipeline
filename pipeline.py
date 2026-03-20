from dataclasses import dataclass

from domain.documents import SourceDocument
from domain.types import DataCategory
from networks.mongo import MongoWarehouse
from steps.load_to_vector_db import load_to_vector_db
from steps.query_data_warehouse import query_data_warehouse
from steps.rag import chunk_and_embed, generate_answer, retrieve_context


@dataclass
class IngestionReport:
    raw_documents: int
    embedded_chunks: int
    mongo_loaded: bool
    qdrant_loaded: bool


class RAGPipeline:
    def __init__(self) -> None:
        # MongoDB remains the source of truth; Qdrant is only the retrieval index.
        self.warehouse = MongoWarehouse()
        self.warehouse.ensure_indexes()

    def ingest(self, documents: list[SourceDocument]) -> IngestionReport:
        # Use this path when new documents are provided directly to the RAG repo.
        mongo_loaded = self._store_raw_documents(documents)
        embedded_chunks = chunk_and_embed(documents)
        qdrant_loaded = load_to_vector_db(embedded_chunks)

        return IngestionReport(
            raw_documents=len(documents),
            embedded_chunks=len(embedded_chunks),
            mongo_loaded=mongo_loaded,
            qdrant_loaded=qdrant_loaded,
        )

    def index_existing_documents(
        self,
        author_full_names: list[str] | None = None,
        topic_query: str | None = None,
        collection_names: list[DataCategory] | None = None,
        limit: int | None = None,
    ) -> IngestionReport:
        # This is the common path after the upstream ETL has already written to MongoDB.
        documents = self.query_documents(
            author_full_names=author_full_names,
            topic_query=topic_query,
            collection_names=collection_names,
            limit=limit,
        )
        embedded_chunks = chunk_and_embed(documents)
        qdrant_loaded = load_to_vector_db(embedded_chunks)

        return IngestionReport(
            raw_documents=len(documents),
            embedded_chunks=len(embedded_chunks),
            mongo_loaded=True,
            qdrant_loaded=qdrant_loaded,
        )

    def answer(
        self,
        question: str,
        limit: int | None = None,
        topic_query: str | None = None,
        collection_names: list[DataCategory] | None = None,
    ) -> dict:
        # Retrieval and answer generation are intentionally split so each stage can evolve independently.
        retrieved_context = retrieve_context(
            question=question,
            limit=limit,
            topic_query=topic_query,
            collection_names=collection_names,
        )
        return generate_answer(question=question, retrieved_context=retrieved_context)

    def query_documents(
        self,
        author_full_names: list[str] | None = None,
        topic_query: str | None = None,
        collection_names: list[DataCategory] | None = None,
        limit: int | None = None,
    ) -> list[SourceDocument]:
        return query_data_warehouse(
            author_full_names=author_full_names,
            topic_query=topic_query,
            collection_names=collection_names,
            limit=limit,
        )

    def _store_raw_documents(self, documents: list[SourceDocument]) -> bool:
        return self.warehouse.insert_documents(documents)
