from qdrant_client import QdrantClient

from settings import settings


def _build_connection() -> QdrantClient:
    if settings.USE_QDRANT_CLOUD and settings.QDRANT_CLOUD_URL:
        return QdrantClient(url=settings.QDRANT_CLOUD_URL, api_key=settings.QDRANT_APIKEY)

    return QdrantClient(host=settings.QDRANT_DATABASE_HOST, port=settings.QDRANT_DATABASE_PORT)


connection = _build_connection()
