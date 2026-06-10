from typing import Protocol

EMBEDDING_MODEL_NAME = "BAAI/bge-small-en-v1.5"
EMBEDDING_DIMENSIONS = 384


class EmbeddingVector(Protocol):
    def tolist(self) -> list[float]: ...


class EmbeddingModel(Protocol):
    def encode(
        self,
        content: str,
        *,
        normalize_embeddings: bool,
    ) -> EmbeddingVector: ...


def load_embedding_model() -> EmbeddingModel:
    # Keep the ML stack out of imports used by Alembic and other lightweight commands.
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(EMBEDDING_MODEL_NAME)


def generate_embedding(model: EmbeddingModel, content: str) -> list[float]:
    # Unit vectors are ready for cosine similarity and dot-product search in phase 2.
    return model.encode(content, normalize_embeddings=True).tolist()
