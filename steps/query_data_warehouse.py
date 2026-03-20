from domain.documents import SourceDocument
from domain.types import DataCategory
from networks.mongo import MongoWarehouse


def query_data_warehouse(
    author_full_names: list[str] | None = None,
    topic_query: str | None = None,
    collection_names: list[DataCategory] | None = None,
    limit: int | None = None,
) -> list[SourceDocument]:
    warehouse = MongoWarehouse()
    warehouse.ensure_indexes()
    return warehouse.find_source_documents(
        collection_names=collection_names,
        created_by_user_names=author_full_names,
        topic_query=topic_query,
        limit=limit,
    )


def summarize_raw_documents(documents: list[SourceDocument]) -> dict:
    metadata = {"num_documents": len(documents)}
    for document in documents:
        collection = document.collection_name.value
        if collection not in metadata:
            metadata[collection] = {"authors": [], "num_documents": 0}

        metadata[collection]["num_documents"] += 1
        metadata[collection]["authors"].append(document.created_by_user_name)

    for value in metadata.values():
        if isinstance(value, dict) and "authors" in value:
            value["authors"] = sorted(set(value["authors"]))

    return metadata
