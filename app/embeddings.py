from typing import Protocol

EMBEDDING_MODEL_NAME = "BAAI/bge-small-en-v1.5"
EMBEDDING_DIMENSIONS = 384
QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "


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


def generate_document_embedding(model: EmbeddingModel, content: str) -> list[float]:
    # BGE passages are encoded without the retrieval instruction.
    return model.encode(content, normalize_embeddings=True).tolist()


def generate_query_embedding(model: EmbeddingModel, query: str) -> list[float]:
    # BGE recommends this instruction when short queries retrieve longer passages.
    return model.encode(QUERY_INSTRUCTION + query, normalize_embeddings=True).tolist()
