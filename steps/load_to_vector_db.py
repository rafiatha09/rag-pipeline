from loguru import logger

from qdrant_client.http import exceptions
from qdrant_client.models import Distance, VectorParams

from domain.embedded_chunks import EmbeddedChunk
from qdrant_store import connection
from settings import settings
from utils import batch


def load_to_vector_db(documents: list[EmbeddedChunk], batch_size: int = 32) -> bool:
    if not documents:
        return True

    logger.info(f"Loading {len(documents)} documents into the vector database.")
    # The first embedding defines the collection vector size for new indexes.
    _ensure_collection(vector_size=len(documents[0].embedding))

    for documents_batch in batch(documents, size=batch_size):
        try:
            connection.upsert(
                collection_name=settings.QDRANT_COLLECTION_NAME,
                points=[document.to_point() for document in documents_batch],
                wait=True,
            )
        except Exception as exc:
            logger.error(f"Failed to insert documents into {settings.QDRANT_COLLECTION_NAME}: {exc!s}")
            return False

    return True


def _ensure_collection(vector_size: int) -> None:
    try:
        connection.get_collection(collection_name=settings.QDRANT_COLLECTION_NAME)
    except exceptions.UnexpectedResponse:
        # Create the collection lazily so local development does not require a manual setup step.
        connection.create_collection(
            collection_name=settings.QDRANT_COLLECTION_NAME,
            vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
        )
