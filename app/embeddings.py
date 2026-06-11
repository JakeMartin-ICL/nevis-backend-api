from typing import Protocol, cast

EMBEDDING_MODEL_NAME = "BAAI/bge-small-en-v1.5"
EMBEDDING_DIMENSIONS = 384
QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "
DOCUMENT_CHUNK_TOKEN_LIMIT = 400
DOCUMENT_CHUNK_TOKEN_OVERLAP = 50


class EmbeddingResult(Protocol):
    def tolist(self) -> list[float] | list[list[float]]: ...


class EmbeddingTokenizer(Protocol):
    def encode(
        self,
        content: str,
        *,
        add_special_tokens: bool,
        verbose: bool,
    ) -> list[int]: ...

    def decode(
        self,
        token_ids: list[int],
        *,
        skip_special_tokens: bool,
        clean_up_tokenization_spaces: bool,
    ) -> str: ...


class EmbeddingModel(Protocol):
    tokenizer: EmbeddingTokenizer

    def encode(
        self,
        content: str | list[str],
        *,
        normalize_embeddings: bool,
    ) -> EmbeddingResult: ...


def load_embedding_model() -> EmbeddingModel:
    # Keep the ML stack out of imports used by Alembic and other lightweight commands.
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(EMBEDDING_MODEL_NAME)


def chunk_document_content(model: EmbeddingModel, content: str) -> list[str]:
    # We intentionally inspect the full token sequence before splitting it, so suppress the
    # tokenizer's max-length warning; only the bounded chunks are passed through the model.
    token_ids = model.tokenizer.encode(
        content,
        add_special_tokens=False,
        verbose=False,
    )
    if len(token_ids) <= DOCUMENT_CHUNK_TOKEN_LIMIT:
        return [content]

    chunks: list[str] = []
    step = DOCUMENT_CHUNK_TOKEN_LIMIT - DOCUMENT_CHUNK_TOKEN_OVERLAP
    for start in range(0, len(token_ids), step):
        end = min(start + DOCUMENT_CHUNK_TOKEN_LIMIT, len(token_ids))
        chunk = model.tokenizer.decode(
            token_ids[start:end],
            skip_special_tokens=True,
            clean_up_tokenization_spaces=True,
        ).strip()
        if chunk:
            chunks.append(chunk)
        if end == len(token_ids):
            break
    return chunks


def generate_document_embeddings(
    model: EmbeddingModel,
    title: str,
    content: str,
) -> tuple[list[float], list[tuple[str, list[float]]]]:
    chunks = chunk_document_content(model, content)
    # Encode the title and passage chunks together so ingestion uses one batched model call.
    embeddings = cast(
        list[list[float]],
        model.encode([title, *chunks], normalize_embeddings=True).tolist(),
    )
    return embeddings[0], list(zip(chunks, embeddings[1:], strict=True))


def generate_query_embedding(model: EmbeddingModel, query: str) -> list[float]:
    # BGE recommends this instruction when short queries retrieve longer passages.
    return cast(
        list[float],
        model.encode(
            QUERY_INSTRUCTION + query,
            normalize_embeddings=True,
        ).tolist(),
    )
