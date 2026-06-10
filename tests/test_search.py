import uuid

from fastapi.testclient import TestClient
from sqlalchemy.dialects import postgresql
from sqlalchemy.orm import Session

import app.api as api_module
from app.embeddings import QUERY_INSTRUCTION
from app.models import Client, Document
from app.search import (
    DEFAULT_SEARCH_RESULT_LIMIT,
    DOCUMENT_SIMILARITY_THRESHOLD,
    MAX_SEARCH_RESULT_LIMIT,
    document_search_statement,
)


def test_search_finds_client_by_partial_email(
    client: TestClient,
    embedding_model,
    monkeypatch,
) -> None:
    client.post(
        "/clients",
        json={
            "first_name": "John",
            "last_name": "Doe",
            "email": "john.doe@neviswealth.com",
        },
    )
    monkeypatch.setattr(api_module, "search_documents", lambda *_: [])

    response = client.get("/search", params={"q": "NevisWealth"})

    assert response.status_code == 200
    assert response.json()[0]["type"] == "client"
    assert response.json()[0]["email"] == "john.doe@neviswealth.com"
    assert response.json()[0]["score"] == 1.0
    assert embedding_model.calls == [(QUERY_INSTRUCTION + "NevisWealth", True)]


def test_search_returns_document_with_similarity_score(
    client: TestClient,
    db_session: Session,
    monkeypatch,
) -> None:
    owner = Client(
        id=uuid.uuid4(),
        first_name="John",
        last_name="Doe",
        email="john@example.com",
        social_links=[],
    )
    document = Document(
        id=uuid.uuid4(),
        client_id=owner.id,
        title="Address evidence",
        content="Utility bill dated May 2026",
        embedding=[0.5] * 384,
    )
    db_session.add_all([owner, document])
    db_session.commit()
    db_session.refresh(document)

    monkeypatch.setattr(api_module, "search_clients", lambda *_: [])
    monkeypatch.setattr(api_module, "search_documents", lambda *_: [(document, 0.73)])

    response = client.get("/search", params={"q": "address proof"})

    assert response.status_code == 200
    assert response.json() == [
        {
            "type": "document",
            "score": 0.73,
            "id": str(document.id),
            "client_id": str(owner.id),
            "title": "Address evidence",
            "content": "Utility bill dated May 2026",
            "created_at": document.created_at.isoformat().replace("+00:00", "Z"),
        }
    ]


def test_search_defaults_to_25_results(client: TestClient, monkeypatch) -> None:
    clients = [
        Client(
            id=uuid.uuid4(),
            first_name=f"Client{i}",
            last_name="Result",
            email=f"client{i}@example.com",
            social_links=[],
        )
        for i in range(DEFAULT_SEARCH_RESULT_LIMIT + 5)
    ]
    monkeypatch.setattr(api_module, "search_clients", lambda *_: clients)
    monkeypatch.setattr(api_module, "search_documents", lambda *_: [])

    response = client.get("/search", params={"q": "client"})

    assert response.status_code == 200
    assert len(response.json()) == DEFAULT_SEARCH_RESULT_LIMIT


def test_search_accepts_a_smaller_result_limit(client: TestClient, monkeypatch) -> None:
    clients = [
        Client(
            id=uuid.uuid4(),
            first_name=f"Client{i}",
            last_name="Result",
            email=f"client{i}@example.com",
            social_links=[],
        )
        for i in range(3)
    ]
    monkeypatch.setattr(api_module, "search_clients", lambda *_: clients)
    monkeypatch.setattr(api_module, "search_documents", lambda *_: [])

    response = client.get("/search", params={"q": "client", "limit": 2})

    assert response.status_code == 200
    assert len(response.json()) == 2


def test_search_accepts_limit_up_to_100(client: TestClient, monkeypatch) -> None:
    clients = [
        Client(
            id=uuid.uuid4(),
            first_name=f"Client{i}",
            last_name="Result",
            email=f"client{i}@example.com",
            social_links=[],
        )
        for i in range(MAX_SEARCH_RESULT_LIMIT)
    ]
    monkeypatch.setattr(api_module, "search_clients", lambda *_: clients)
    monkeypatch.setattr(api_module, "search_documents", lambda *_: [])

    response = client.get("/search", params={"q": "client", "limit": 100})

    assert response.status_code == 200
    assert len(response.json()) == MAX_SEARCH_RESULT_LIMIT


def test_search_rejects_limit_over_100(client: TestClient) -> None:
    response = client.get("/search", params={"q": "client", "limit": 101})

    assert response.status_code == 422


def test_document_search_uses_cosine_distance_and_threshold() -> None:
    statement = document_search_statement([0.0] * 384, DEFAULT_SEARCH_RESULT_LIMIT)
    compiled = statement.compile(dialect=postgresql.dialect())

    assert "<=>" in str(compiled)
    assert DOCUMENT_SIMILARITY_THRESHOLD in compiled.params.values()


def test_search_rejects_blank_query(client: TestClient) -> None:
    response = client.get("/search", params={"q": "   "})

    assert response.status_code == 422
