import uuid
from datetime import datetime

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.embeddings import (
    DOCUMENT_CHUNK_TOKEN_LIMIT,
    DOCUMENT_CHUNK_TOKEN_OVERLAP,
    EMBEDDING_DIMENSIONS,
)
from app.models import Document, DocumentChunk


def test_create_document_for_client(
    client: TestClient,
    db_session: Session,
    embedding_model,
) -> None:
    client_response = client.post(
        "/clients",
        json={
            "first_name": "John",
            "last_name": "Doe",
            "email": "john.doe@neviswealth.com",
        },
    )
    client_id = client_response.json()["id"]

    response = client.post(
        f"/clients/{client_id}/documents",
        json={
            "title": "Address proof",
            "content": "Utility bill dated May 2026",
        },
    )

    assert response.status_code == 201
    created_at = response.json()["created_at"]
    assert datetime.fromisoformat(created_at)
    assert response.json() == {
        "id": response.json()["id"],
        "client_id": client_id,
        "title": "Address proof",
        "content": "Utility bill dated May 2026",
        "summary": None,
        "created_at": created_at,
    }
    assert embedding_model.calls == [
        (["Address proof", "Utility bill dated May 2026"], True)
    ]

    document = db_session.scalar(select(Document))
    assert document is not None
    assert document.title_embedding is not None
    assert list(document.title_embedding) == [0.5] * EMBEDDING_DIMENSIONS
    chunk = db_session.scalar(select(DocumentChunk))
    assert chunk is not None
    assert chunk.document_id == document.id
    assert chunk.position == 0
    assert chunk.content == document.content
    assert len(chunk.embedding) == EMBEDDING_DIMENSIONS
    assert list(chunk.embedding) == [0.5] * EMBEDDING_DIMENSIONS


def test_create_long_document_generates_overlapping_chunks(
    client: TestClient,
    db_session: Session,
    embedding_model,
) -> None:
    client_response = client.post(
        "/clients",
        json={
            "first_name": "John",
            "last_name": "Doe",
            "email": "long-document@example.com",
        },
    )
    words = [f"word{index}" for index in range(801)]
    content = " ".join(words)

    response = client.post(
        f"/clients/{client_response.json()['id']}/documents",
        json={"title": "Long report", "content": content},
    )

    assert response.status_code == 201
    chunks = list(
        db_session.scalars(select(DocumentChunk).order_by(DocumentChunk.position))
    )
    assert len(chunks) == 3
    assert [chunk.position for chunk in chunks] == [0, 1, 2]
    assert chunks[0].content.split()[-DOCUMENT_CHUNK_TOKEN_OVERLAP:] == (
        chunks[1].content.split()[:DOCUMENT_CHUNK_TOKEN_OVERLAP]
    )
    assert chunks[1].content.split()[-DOCUMENT_CHUNK_TOKEN_OVERLAP:] == (
        chunks[2].content.split()[:DOCUMENT_CHUNK_TOKEN_OVERLAP]
    )
    assert len(chunks[0].content.split()) == DOCUMENT_CHUNK_TOKEN_LIMIT
    assert chunks[-1].content.endswith("word800")
    assert embedding_model.calls == [
        (["Long report", *[chunk.content for chunk in chunks]], True)
    ]


def test_create_document_for_unknown_client_returns_not_found(client: TestClient) -> None:
    response = client.post(
        f"/clients/{uuid.uuid4()}/documents",
        json={"title": "Address proof", "content": "Utility bill"},
    )

    assert response.status_code == 404
    assert response.json() == {"detail": "Client not found"}


def test_document_route_uses_specified_path_parameter_name(client: TestClient) -> None:
    openapi_schema = client.get("/openapi.json").json()
    path_parameters = openapi_schema["paths"]["/clients/{id}/documents"]["post"]["parameters"]

    assert path_parameters[0]["name"] == "id"


@pytest.mark.parametrize(
    ("payload", "missing_field"),
    [
        ({"content": "Utility bill"}, "title"),
        ({"title": "Address proof"}, "content"),
    ],
)
def test_create_document_rejects_missing_required_field(
    client: TestClient,
    payload: dict[str, str],
    missing_field: str,
) -> None:
    response = client.post(
        f"/clients/{uuid.uuid4()}/documents",
        json=payload,
    )

    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", missing_field]
