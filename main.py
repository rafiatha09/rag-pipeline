import argparse
from dataclasses import asdict
import json
from pathlib import Path

from domain.documents import SourceDocument
from domain.types import DataCategory
from pipeline import RAGPipeline
from settings import settings


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the MongoDB -> Hugging Face -> Qdrant RAG pipeline.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    ingest_parser = subparsers.add_parser("ingest-json", help="Ingest documents from a JSON file.")
    ingest_parser.add_argument("path", type=Path, help="Path to a JSON file containing documents.")

    index_parser = subparsers.add_parser("index-mongo", help="Read documents from MongoDB and index them into Qdrant.")
    index_parser.add_argument("--author", action="append", dest="authors", help="Filter by author full name.")
    index_parser.add_argument("--topic", default=None, help="Filter by topic query.")
    index_parser.add_argument("--collection", action="append", dest="collections", help="Filter by collection name.")
    index_parser.add_argument("--limit", type=int, default=settings.RAG_DEFAULT_INDEX_LIMIT, help="Max documents to index.")

    answer_parser = subparsers.add_parser("answer", help="Answer a question from indexed documents.")
    answer_parser.add_argument("question", help="Question to ask.")
    answer_parser.add_argument("--limit", type=int, default=None, help="Number of chunks to return.")
    answer_parser.add_argument("--topic", default=None, help="Optional topic filter applied after retrieval.")
    answer_parser.add_argument("--collection", action="append", dest="collections", help="Optional collection filter.")

    query_parser = subparsers.add_parser("query-docs", help="Read source documents from MongoDB.")
    query_parser.add_argument("--author", action="append", dest="authors", help="Filter by author full name.")
    query_parser.add_argument("--topic", default=None, help="Filter by topic query.")
    query_parser.add_argument("--collection", action="append", dest="collections", help="Filter by collection name.")
    query_parser.add_argument("--limit", type=int, default=50, help="Maximum documents to fetch.")

    return parser


def ingest_json(path: Path) -> None:
    documents_payload = json.loads(path.read_text())
    documents = [build_source_document(payload) for payload in documents_payload]

    report = RAGPipeline().ingest(documents)
    print(json.dumps(asdict(report), indent=2))


def answer_question(
    question: str,
    limit: int | None,
    topic_query: str | None,
    collections: list[str] | None,
) -> None:
    result = RAGPipeline().answer(
        question=question,
        limit=limit,
        topic_query=topic_query,
        collection_names=parse_collections(collections),
    )
    print(json.dumps(result, indent=2, default=str))


def index_mongo(
    authors: list[str] | None,
    topic_query: str | None,
    collections: list[str] | None,
    limit: int | None,
) -> None:
    report = RAGPipeline().index_existing_documents(
        author_full_names=authors,
        topic_query=topic_query,
        collection_names=parse_collections(collections),
        limit=limit,
    )
    print(json.dumps(asdict(report), indent=2))


def query_documents(
    authors: list[str] | None,
    topic_query: str | None,
    collections: list[str] | None,
    limit: int | None,
) -> None:
    documents = RAGPipeline().query_documents(
        author_full_names=authors,
        topic_query=topic_query,
        collection_names=parse_collections(collections),
        limit=limit,
    )
    print(json.dumps([document.model_dump() for document in documents], indent=2, default=str))


def build_source_document(payload: dict) -> SourceDocument:
    normalized = dict(payload)
    # Support either the ETL-style field name or a friendlier generic "type" key.
    collection_name = normalized.pop("collection_name", normalized.pop("type", None))
    if collection_name is None:
        raise ValueError("Each document must define 'collection_name' or 'type'.")

    normalized["collection_name"] = DataCategory(collection_name)
    return SourceDocument(**normalized)


def parse_collections(collections: list[str] | None) -> list[DataCategory] | None:
    if not collections:
        return None
    return [DataCategory(collection) for collection in collections]


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "ingest-json":
        ingest_json(args.path)
    elif args.command == "index-mongo":
        index_mongo(args.authors, args.topic, args.collections, args.limit)
    elif args.command == "answer":
        answer_question(args.question, args.limit, args.topic, args.collections)
    elif args.command == "query-docs":
        query_documents(args.authors, args.topic, args.collections, args.limit)


if __name__ == "__main__":
    main()
