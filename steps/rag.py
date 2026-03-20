from __future__ import annotations

from dataclasses import dataclass
from hashlib import md5

from loguru import logger
from qdrant_client.http import exceptions

from domain.chunks import DocumentChunk
from domain.documents import SourceDocument
from domain.embedded_chunks import EmbeddedChunk
from domain.exceptions import ImproperlyConfigured
from domain.queries import Query
from domain.types import DataCategory
from networks import VertexAIGenerationModelSingleton, get_embedding_model
from qdrant_store import connection
from settings import settings
from utils import batch


@dataclass
class RetrievalResult:
    chunk: EmbeddedChunk
    score: float | None = None


def chunk_and_embed(documents: list[SourceDocument], embed_batch_size: int = 10) -> list[EmbeddedChunk]:
    if not documents:
        return []

    # Embeddings are generated with the shared Hugging Face model configured for this project.
    embedder = get_embedding_model()
    chunks: list[DocumentChunk] = []
    for document in documents:
        chunk_config = _chunk_config_for(document.collection_name)
        text = _clean_text(document.build_searchable_text())
        for chunk_index, chunk in enumerate(
            _split_text(
                text=text,
                chunk_size=chunk_config["chunk_size"],
                chunk_overlap=chunk_config["chunk_overlap"],
            )
        ):
            # A deterministic chunk id keeps re-indexing stable for the same document content.
            chunk_id = md5(f"{document.id}:{chunk_index}:{chunk}".encode("utf-8")).hexdigest()
            chunks.append(
                DocumentChunk(
                    id=chunk_id,
                    document_id=document.id,
                    collection_name=document.collection_name,
                    chunk_index=chunk_index,
                    content=chunk,
                    title=document.title,
                    link=document.link,
                    source=document.source,
                    source_domain=document.source_domain,
                    platform=document.platform,
                    topic_query=document.topic_query,
                    created_by_user_id=document.created_by_user_id,
                    created_by_user_name=document.created_by_user_name,
                    published_at=document.published_at,
                    tags=document.tags,
                    ai_topics=document.ai_topics,
                    metadata=chunk_config,
                )
            )

    embedded_chunks: list[EmbeddedChunk] = []
    for batched_chunks in batch(chunks, embed_batch_size):
        embeddings = embedder.embed_documents([chunk.content for chunk in batched_chunks])
        for chunk, embedding in zip(batched_chunks, embeddings, strict=False):
            embedded_chunks.append(
                EmbeddedChunk(
                    id=chunk.id,
                    document_id=chunk.document_id,
                    collection_name=chunk.collection_name,
                    chunk_index=chunk.chunk_index,
                    content=chunk.content,
                    embedding=embedding,
                    title=chunk.title,
                    link=chunk.link,
                    source=chunk.source,
                    source_domain=chunk.source_domain,
                    platform=chunk.platform,
                    topic_query=chunk.topic_query,
                    created_by_user_id=chunk.created_by_user_id,
                    created_by_user_name=chunk.created_by_user_name,
                    published_at=chunk.published_at.isoformat() if chunk.published_at else None,
                    tags=chunk.tags,
                    ai_topics=chunk.ai_topics,
                    metadata=chunk.metadata,
                )
            )

    return embedded_chunks


def retrieve_context(
    question: str,
    limit: int | None = None,
    topic_query: str | None = None,
    collection_names: list[DataCategory] | None = None,
) -> list[RetrievalResult]:
    query = Query(content=question)
    embedded_query = get_embedding_model().embed_query(query.content)

    limit = limit or settings.RAG_TOP_K
    # Pull a slightly wider candidate set so topic/collection filters still leave enough results.
    search_limit = max(limit, settings.RAG_SEARCH_CANDIDATE_LIMIT)

    try:
        points = _search_qdrant_points(query_vector=embedded_query, limit=search_limit)
    except exceptions.UnexpectedResponse:
        logger.warning("Qdrant collection does not exist yet. Run indexing first.")
        return []

    allowed_collections = set(collection_names or [])
    ranked: list[RetrievalResult] = []
    for point in points:
        chunk = EmbeddedChunk.from_point(point)
        # These are post-search filters applied on top of vector similarity.
        if topic_query and chunk.topic_query != topic_query:
            continue
        if allowed_collections and chunk.collection_name not in allowed_collections:
            continue
        ranked.append(RetrievalResult(chunk=chunk, score=chunk.score))
        if len(ranked) >= limit:
            break

    return ranked


def generate_answer(question: str, retrieved_context: list[RetrievalResult]) -> dict:
    context_blocks = []
    citations = []
    for index, result in enumerate(retrieved_context, start=1):
        source_label = result.chunk.link or f"{result.chunk.collection_name.value}:{result.chunk.document_id}"
        title_line = result.chunk.title or result.chunk.source_domain
        context_blocks.append(f"[{index}] {title_line}\nSource: {source_label}\n{result.chunk.content}")
        citations.append(
            {
                "rank": index,
                "score": result.score,
                "collection": result.chunk.collection_name.value,
                "document_id": result.chunk.document_id,
                "source": source_label,
            }
        )

    context = "\n\n".join(context_blocks)[: settings.RAG_PROMPT_MAX_CONTEXT_CHARS]
    fallback_answer = "No grounded context found." if not context else f"Context for question: {question}\n\n{context}"

    if not context:
        return {"answer": fallback_answer, "citations": citations, "used_llm": False}

    try:
        # Generation is optional; if Vertex is not configured we still return grounded evidence.
        answer_text = VertexAIGenerationModelSingleton().generate_answer(question=question, context=context)
    except ImproperlyConfigured:
        answer_text = fallback_answer
        used_llm = False
    else:
        if not answer_text:
            answer_text = fallback_answer
        used_llm = True

    return {"answer": answer_text, "citations": citations, "used_llm": used_llm}


def summarize_chunks(chunks: list[DocumentChunk]) -> dict:
    metadata = {"num_chunks": len(chunks)}
    for chunk in chunks:
        category = chunk.collection_name.value
        if category not in metadata:
            metadata[category] = {"authors": [], "num_chunks": 0}

        metadata[category]["num_chunks"] += 1
        metadata[category]["authors"].append(chunk.created_by_user_name)

    for value in metadata.values():
        if isinstance(value, dict) and "authors" in value:
            value["authors"] = sorted(set(value["authors"]))

    return metadata


def _chunk_config_for(collection_name: DataCategory) -> dict[str, int]:
    # Different sources behave differently, so chunk sizes are tuned per content type.
    if collection_name == DataCategory.GITHUB:
        return {"chunk_size": 1800, "chunk_overlap": 180}
    if collection_name == DataCategory.RESEARCH_PAPERS:
        return {"chunk_size": 2200, "chunk_overlap": 220}
    if collection_name == DataCategory.JOB_POSTINGS:
        return {"chunk_size": 900, "chunk_overlap": 90}

    return {"chunk_size": 1400, "chunk_overlap": 140}


def _clean_text(text: str) -> str:
    return " ".join(text.split())


def _split_text(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        if end < len(text):
            # Prefer breaking on whitespace so chunks stay readable for both embeddings and prompts.
            split_at = text.rfind(" ", start + max(chunk_size // 2, 1), end)
            if split_at > start:
                end = split_at

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= len(text):
            break
        start = max(end - chunk_overlap, start + 1)

    return chunks


def _search_qdrant_points(query_vector: list[float], limit: int):
    # `query_points` is the newer client API, while `search` is available on older releases.
    if hasattr(connection, "query_points"):
        response = connection.query_points(
            collection_name=settings.QDRANT_COLLECTION_NAME,
            query=query_vector,
            limit=limit,
            with_payload=True,
            with_vectors=False,
        )
        return getattr(response, "points", response)

    if hasattr(connection, "search"):
        return connection.search(
            collection_name=settings.QDRANT_COLLECTION_NAME,
            query_vector=query_vector,
            limit=limit,
            with_payload=True,
            with_vectors=False,
        )

    raise AttributeError("The configured Qdrant client does not support `query_points` or `search`.")
