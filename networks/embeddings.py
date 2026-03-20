from __future__ import annotations

from functools import cached_property

from domain.exceptions import ImproperlyConfigured
from settings import settings

from .base import SingletonMeta

try:
    from google import genai
    from google.genai import types as genai_types
except ImportError:  # pragma: no cover
    genai = None
    genai_types = None

try:
    from sentence_transformers import SentenceTransformer
except ImportError:  # pragma: no cover
    SentenceTransformer = None


class HuggingFaceEmbeddingModelSingleton(metaclass=SingletonMeta):
    def __init__(self) -> None:
        if SentenceTransformer is None:
            raise ImproperlyConfigured(
                "Hugging Face embedding dependencies are missing. Install sentence-transformers before running the RAG pipeline."
            )

        self._model = SentenceTransformer(
            settings.HUGGINGFACE_EMBEDDING_MODEL,
            device=settings.HUGGINGFACE_EMBEDDING_DEVICE,
        )

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []

        embeddings = self._model.encode(
            texts,
            normalize_embeddings=settings.HUGGINGFACE_NORMALIZE_EMBEDDINGS,
            convert_to_numpy=True,
        )
        return embeddings.tolist()

    def embed_query(self, text: str) -> list[float]:
        embedding = self._model.encode(
            text,
            normalize_embeddings=settings.HUGGINGFACE_NORMALIZE_EMBEDDINGS,
            convert_to_numpy=True,
        )
        return embedding.tolist()


class VertexAIClientMixin:
    @cached_property
    def client(self):
        if genai is None or genai_types is None:
            raise ImproperlyConfigured(
                "Vertex AI generation dependencies are missing. Install google-genai before using answer generation."
            )

        http_options = genai_types.HttpOptions(api_version="v1")

        if settings.VERTEX_AI_API_KEY:
            return genai.Client(vertexai=True, api_key=settings.VERTEX_AI_API_KEY, http_options=http_options)

        if not settings.VERTEX_AI_PROJECT_ID:
            raise ImproperlyConfigured(
                "Set VERTEX_AI_API_KEY for key-based auth or VERTEX_AI_PROJECT_ID for standard Vertex AI auth."
            )

        return genai.Client(
            vertexai=True,
            project=settings.VERTEX_AI_PROJECT_ID,
            location=settings.VERTEX_AI_LOCATION,
            http_options=http_options,
        )


class VertexAIGenerationModelSingleton(VertexAIClientMixin, metaclass=SingletonMeta):
    def generate_answer(self, question: str, context: str) -> str:
        if not settings.VERTEX_AI_GENERATION_MODEL:
            raise ImproperlyConfigured("VERTEX_AI_GENERATION_MODEL must be configured to generate final answers.")

        prompt = (
            "You are an AI market intelligence assistant.\n"
            "Answer only from the supplied context.\n"
            "If the context is not sufficient, say that clearly.\n"
            "Always cite evidence using the bracket ids already present in the context.\n\n"
            f"Question: {question}\n\n"
            f"Context:\n{context}"
        )
        print("test")
        print(settings.VERTEX_AI_GENERATION_MODEL)
        response = self.client.models.generate_content(
            model=settings.VERTEX_AI_GENERATION_MODEL,
            contents=prompt,
        )
        return getattr(response, "text", "").strip()


def get_embedding_model() -> HuggingFaceEmbeddingModelSingleton:
    # Embeddings are standardized on Hugging Face for this project.
    return HuggingFaceEmbeddingModelSingleton()
