import uuid

import pytest
from sqlalchemy.orm import Session

from app.embeddings import (
    EMBEDDING_DIMENSIONS,
    generate_document_embeddings,
    generate_query_embedding,
    load_embedding_model,
)
from app.models import Client, Document, DocumentChunk
from app.search import DOCUMENT_SIMILARITY_THRESHOLD, search_documents


def test_real_bge_vectors_retrieve_documents_by_title_and_content(
    db_session: Session,
) -> None:
    model = load_embedding_model()
    title_embedding, embedded_chunks = generate_document_embeddings(
        model,
        "Address proof",
        "Utility bill dated May 2026",
    )
    owner = Client(
        id=uuid.uuid4(),
        first_name="John",
        last_name="Doe",
        email="real-embedding@example.com",
        social_links=[],
    )
    document = Document(
        id=uuid.uuid4(),
        client_id=owner.id,
        title="Address proof",
        title_embedding=title_embedding,
        content="Utility bill dated May 2026",
        chunks=[
            DocumentChunk(position=index, content=content, embedding=embedding)
            for index, (content, embedding) in enumerate(embedded_chunks)
        ],
    )
    content_title_embedding, content_chunks = generate_document_embeddings(
        model,
        "Household account",
        "A recent utility bill showing the client's home address.",
    )
    content_match = Document(
        id=uuid.uuid4(),
        client_id=owner.id,
        title="Household account",
        title_embedding=content_title_embedding,
        content="A recent utility bill showing the client's home address.",
        chunks=[
            DocumentChunk(position=index, content=content, embedding=embedding)
            for index, (content, embedding) in enumerate(content_chunks)
        ],
    )
    db_session.add_all([owner, document, content_match])
    db_session.commit()

    query_embedding = generate_query_embedding(model, "address proof")
    results = search_documents(db_session, query_embedding, limit=5)
    title_similarity = sum(
        title_value * query_value
        for title_value, query_value in zip(
            title_embedding,
            query_embedding,
            strict=True,
        )
    )
    content_similarity = sum(
        content_value * query_value
        for content_value, query_value in zip(
            content_chunks[0][1],
            query_embedding,
            strict=True,
        )
    )
    result_ids = {result.id for result, _ in results}

    assert len(title_embedding) == EMBEDDING_DIMENSIONS
    assert title_similarity >= DOCUMENT_SIMILARITY_THRESHOLD
    assert content_similarity >= DOCUMENT_SIMILARITY_THRESHOLD
    assert result_ids == {document.id, content_match.id}
    assert dict((result.id, score) for result, score in results)[document.id] == (
        pytest.approx(title_similarity)
    )
