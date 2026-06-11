import uuid

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.dialects import postgresql
from sqlalchemy.orm import Session

import app.api as api_module
from app.embeddings import QUERY_INSTRUCTION
from app.models import Client, Document, DocumentChunk
from app.search import (
    DEFAULT_SEARCH_RESULT_LIMIT_PER_TYPE,
    DOCUMENT_SIMILARITY_THRESHOLD,
    MAX_SEARCH_RESULT_LIMIT_PER_TYPE,
    chunk_document_search_statement,
    client_ilike_search_statement,
    client_trgm_search_statement,
    title_document_search_statement,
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
    monkeypatch.setattr(api_module, "search_clients_trgm", lambda *_: [])

    response = client.get(
        "/search",
        params={"q": "NevisWealth", "document_limit": 0},
    )

    assert response.status_code == 200
    assert response.json()[0]["type"] == "client"
    assert response.json()[0]["email"] == "john.doe@neviswealth.com"
    assert response.json()[0]["score"] == 1.0
    assert embedding_model.calls == []


def test_search_returns_document_with_similarity_score(
    client: TestClient,
    db_session: Session,
    embedding_model,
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
    )
    db_session.add_all([owner, document])
    db_session.commit()
    db_session.refresh(document)

    monkeypatch.setattr(api_module, "search_clients_ilike", lambda *_: [])
    monkeypatch.setattr(api_module, "search_clients_trgm", lambda *_: [])
    monkeypatch.setattr(api_module, "search_documents", lambda *_: [(document, 0.73)])

    response = client.get(
        "/search",
        params={"q": "address proof", "client_limit": 0},
    )

    assert response.status_code == 200
    assert response.json() == [
        {
            "type": "document",
            "score": 0.73,
            "id": str(document.id),
            "client_id": str(owner.id),
            "title": "Address evidence",
            "content": "Utility bill dated May 2026",
            "summary": None,
            "created_at": document.created_at.isoformat().replace("+00:00", "Z"),
        }
    ]
    assert embedding_model.calls == [(QUERY_INSTRUCTION + "address proof", True)]


def test_search_uses_postgres_trigram_matching(
    client: TestClient,
    db_session: Session,
) -> None:
    matched_client = Client(
        id=uuid.uuid4(),
        first_name="John",
        last_name="Doe",
        email="john@example.com",
        social_links=[],
    )
    db_session.add(matched_client)
    db_session.commit()

    response = client.get(
        "/search",
        params={"q": "Jon", "client_limit": 5, "document_limit": 0},
    )

    assert response.status_code == 200
    assert response.json()[0]["id"] == str(matched_client.id)
    assert response.json()[0]["type"] == "client"
    assert 0.25 <= response.json()[0]["score"] < 1.0


def test_search_uses_postgres_vector_cosine_similarity(
    client: TestClient,
    db_session: Session,
    embedding_model,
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
        title_embedding=[1.0] + [0.0] * 383,
        content="Utility bill dated May 2026",
        chunks=[
            DocumentChunk(
                position=0,
                content="Utility bill dated May 2026",
                embedding=[0.5] * 384,
            )
        ],
    )
    db_session.add_all([owner, document])
    db_session.commit()

    response = client.get(
        "/search",
        params={"q": "address proof", "client_limit": 0, "document_limit": 5},
    )

    assert response.status_code == 200
    assert response.json()[0]["id"] == str(document.id)
    assert response.json()[0]["type"] == "document"
    assert response.json()[0]["score"] == pytest.approx(1.0)
    assert embedding_model.calls == [(QUERY_INSTRUCTION + "address proof", True)]


def test_search_returns_document_once_using_its_best_matching_chunk(
    client: TestClient,
    db_session: Session,
) -> None:
    owner = Client(
        id=uuid.uuid4(),
        first_name="John",
        last_name="Doe",
        email="chunked@example.com",
        social_links=[],
    )
    document = Document(
        id=uuid.uuid4(),
        client_id=owner.id,
        title="Long financial report",
        title_embedding=[0.5] * 384,
        content="Opening material followed by address evidence near the end.",
        chunks=[
            DocumentChunk(
                position=0,
                content="Opening material",
                embedding=[1.0] + [0.0] * 383,
            ),
            DocumentChunk(
                position=1,
                content="Utility bill dated May 2026",
                embedding=[0.5] * 384,
            ),
            DocumentChunk(
                position=2,
                content="Further address evidence",
                embedding=[0.5] * 384,
            ),
        ],
    )
    db_session.add_all([owner, document])
    db_session.commit()

    response = client.get(
        "/search",
        params={"q": "address proof", "client_limit": 0, "document_limit": 5},
    )

    assert response.status_code == 200
    assert len(response.json()) == 1
    assert response.json()[0]["id"] == str(document.id)
    assert response.json()[0]["score"] == pytest.approx(1.0)


def test_search_defaults_to_25_results_per_type(
    client: TestClient,
    db_session: Session,
    monkeypatch,
) -> None:
    clients = [
        Client(
            id=uuid.uuid4(),
            first_name=f"Client{i}",
            last_name="Result",
            email=f"client{i}@example.com",
            social_links=[],
        )
        for i in range(DEFAULT_SEARCH_RESULT_LIMIT_PER_TYPE + 5)
    ]
    owner = Client(
        id=uuid.uuid4(),
        first_name="Owner",
        last_name="Example",
        email="owner@example.com",
        social_links=[],
    )
    document = Document(
        id=uuid.uuid4(),
        client_id=owner.id,
        title="Relevant document",
        content="Relevant content",
    )
    db_session.add_all([owner, document])
    db_session.commit()
    db_session.refresh(document)

    monkeypatch.setattr(api_module, "search_clients_ilike", lambda *_: clients)
    monkeypatch.setattr(api_module, "search_clients_trgm", lambda *_: [])
    monkeypatch.setattr(
        api_module,
        "search_documents",
        lambda *_: [
            (document, 1 - index / 100)
            for index in range(DEFAULT_SEARCH_RESULT_LIMIT_PER_TYPE + 5)
        ],
    )

    response = client.get("/search", params={"q": "client"})

    assert response.status_code == 200
    assert len(response.json()) == 2 * DEFAULT_SEARCH_RESULT_LIMIT_PER_TYPE
    assert [result["type"] for result in response.json()].count("client") == 25
    assert [result["type"] for result in response.json()].count("document") == 25


def test_search_accepts_a_smaller_client_limit(client: TestClient, monkeypatch) -> None:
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
    monkeypatch.setattr(api_module, "search_clients_ilike", lambda *_: clients)
    monkeypatch.setattr(api_module, "search_clients_trgm", lambda *_: [])
    monkeypatch.setattr(api_module, "search_documents", lambda *_: [])

    response = client.get(
        "/search",
        params={"q": "client", "client_limit": 2, "document_limit": 0},
    )

    assert response.status_code == 200
    assert len(response.json()) == 2


def test_search_skips_trigram_when_ilike_fills_client_limit(
    client: TestClient,
    monkeypatch,
) -> None:
    clients = [
        Client(
            id=uuid.uuid4(),
            first_name=f"Client{i}",
            last_name="Result",
            email=f"client{i}@example.com",
            social_links=[],
        )
        for i in range(2)
    ]
    monkeypatch.setattr(api_module, "search_clients_ilike", lambda *_: clients)

    def fail_if_called(*_):
        raise AssertionError("trigram search should be skipped")

    monkeypatch.setattr(api_module, "search_clients_trgm", fail_if_called)

    response = client.get(
        "/search",
        params={"q": "client", "client_limit": 2, "document_limit": 0},
    )

    assert response.status_code == 200
    assert len(response.json()) == 2


def test_search_accepts_client_limit_up_to_100(client: TestClient, monkeypatch) -> None:
    clients = [
        Client(
            id=uuid.uuid4(),
            first_name=f"Client{i}",
            last_name="Result",
            email=f"client{i}@example.com",
            social_links=[],
        )
        for i in range(MAX_SEARCH_RESULT_LIMIT_PER_TYPE)
    ]
    monkeypatch.setattr(api_module, "search_clients_ilike", lambda *_: clients)
    monkeypatch.setattr(api_module, "search_clients_trgm", lambda *_: [])
    monkeypatch.setattr(api_module, "search_documents", lambda *_: [])

    response = client.get(
        "/search",
        params={"q": "client", "client_limit": 100, "document_limit": 0},
    )

    assert response.status_code == 200
    assert len(response.json()) == MAX_SEARCH_RESULT_LIMIT_PER_TYPE


@pytest.mark.parametrize(
    ("parameter", "value"),
    [
        ("client_limit", -1),
        ("client_limit", 101),
        ("document_limit", -1),
        ("document_limit", 101),
    ],
)
def test_search_rejects_limit_outside_allowed_range(
    client: TestClient,
    parameter: str,
    value: int,
) -> None:
    response = client.get("/search", params={"q": "client", parameter: value})

    assert response.status_code == 422


def test_search_can_skip_both_result_types(
    client: TestClient,
    embedding_model,
    monkeypatch,
) -> None:
    def fail_if_called(*_):
        raise AssertionError("disabled search path should not run")

    monkeypatch.setattr(api_module, "search_clients_ilike", fail_if_called)
    monkeypatch.setattr(api_module, "search_clients_trgm", fail_if_called)
    monkeypatch.setattr(api_module, "search_documents", fail_if_called)

    response = client.get(
        "/search",
        params={"q": "client", "client_limit": 0, "document_limit": 0},
    )

    assert response.status_code == 200
    assert response.json() == []
    assert embedding_model.calls == []


def test_document_chunk_search_uses_cosine_distance_and_threshold() -> None:
    statement = chunk_document_search_statement(
        [0.0] * 384,
        DEFAULT_SEARCH_RESULT_LIMIT_PER_TYPE,
    )
    compiled = statement.compile(dialect=postgresql.dialect())
    sql = str(compiled)

    assert "<=>" in sql
    assert "JOIN document_chunks" in sql
    assert "ORDER BY document_chunks.embedding <=>" in sql
    assert 1 - DOCUMENT_SIMILARITY_THRESHOLD in compiled.params.values()


def test_document_title_search_uses_cosine_distance_and_threshold() -> None:
    statement = title_document_search_statement(
        [0.0] * 384,
        DEFAULT_SEARCH_RESULT_LIMIT_PER_TYPE,
    )
    compiled = statement.compile(dialect=postgresql.dialect())
    sql = str(compiled)

    assert "<=>" in sql
    assert "documents.title_embedding IS NOT NULL" in sql
    assert "ORDER BY documents.title_embedding <=>" in sql
    assert 1 - DOCUMENT_SIMILARITY_THRESHOLD in compiled.params.values()


def test_client_trgm_search_uses_similarity_and_threshold() -> None:
    statement = client_trgm_search_statement(
        "jon",
        DEFAULT_SEARCH_RESULT_LIMIT_PER_TYPE,
    )
    compiled = statement.compile(dialect=postgresql.dialect())
    sql = str(compiled).lower()

    assert "greatest(" in sql
    assert "similarity(clients.email" in sql
    assert "similarity(clients.first_name" in sql
    assert "similarity(clients.last_name" in sql
    assert "similarity(coalesce(clients.description" in sql
    assert "clients.email %% " in sql
    assert "clients.first_name %% " in sql
    assert "clients.last_name %% " in sql
    assert "clients.description %% " in sql


def test_client_ilike_search_orders_by_trigram_similarity() -> None:
    statement = client_ilike_search_statement(
        "nevis",
        DEFAULT_SEARCH_RESULT_LIMIT_PER_TYPE,
    )
    compiled = statement.compile(dialect=postgresql.dialect())
    sql = str(compiled).lower()

    assert "greatest(" in sql
    assert "similarity(clients.email" in sql
    assert "similarity(clients.first_name" in sql
    assert "similarity(clients.last_name" in sql
    assert "similarity(coalesce(clients.description" in sql
    assert "order by greatest(" in sql
    assert "desc, clients.id" in sql


def test_search_deduplicates_ilike_and_trigram_client_hits(
    client: TestClient,
    monkeypatch,
) -> None:
    matched_client = Client(
        id=uuid.uuid4(),
        first_name="John",
        last_name="Doe",
        email="john@example.com",
        social_links=[],
    )
    monkeypatch.setattr(api_module, "search_clients_ilike", lambda *_: [matched_client])
    monkeypatch.setattr(
        api_module,
        "search_clients_trgm",
        lambda *_: [(matched_client, 0.8)],
    )
    monkeypatch.setattr(api_module, "search_documents", lambda *_: [])

    response = client.get("/search", params={"q": "john"})

    assert response.status_code == 200
    assert len(response.json()) == 1
    assert response.json()[0]["score"] == 1.0


def test_search_preserves_trigram_order_for_ilike_clients(
    client: TestClient,
    monkeypatch,
) -> None:
    stronger_match = Client(
        id=uuid.uuid4(),
        first_name="Nevis",
        last_name="Zulu",
        email="nevis@example.com",
        social_links=[],
    )
    weaker_match = Client(
        id=uuid.uuid4(),
        first_name="Alice",
        last_name="Alpha",
        email="alice@neviswealth.com",
        social_links=[],
    )
    monkeypatch.setattr(
        api_module,
        "search_clients_ilike",
        lambda *_: [stronger_match, weaker_match],
    )
    monkeypatch.setattr(api_module, "search_clients_trgm", lambda *_: [])

    response = client.get(
        "/search",
        params={"q": "nevis", "document_limit": 0},
    )

    assert response.status_code == 200
    assert [result["id"] for result in response.json()] == [
        str(stronger_match.id),
        str(weaker_match.id),
    ]


def test_search_orders_clients_before_higher_scoring_documents(
    client: TestClient,
    db_session: Session,
    monkeypatch,
) -> None:
    matched_client = Client(
        id=uuid.uuid4(),
        first_name="Jonathan",
        last_name="Doe",
        email="jonathan@example.com",
        social_links=[],
    )
    owner = Client(
        id=uuid.uuid4(),
        first_name="Owner",
        last_name="Example",
        email="owner@example.com",
        social_links=[],
    )
    document = Document(
        id=uuid.uuid4(),
        client_id=owner.id,
        title="Relevant document",
        content="Relevant content",
    )
    db_session.add_all([matched_client, owner, document])
    db_session.commit()
    db_session.refresh(document)

    monkeypatch.setattr(api_module, "search_clients_ilike", lambda *_: [])
    monkeypatch.setattr(
        api_module,
        "search_clients_trgm",
        lambda *_: [(matched_client, 0.4)],
    )
    monkeypatch.setattr(api_module, "search_documents", lambda *_: [(document, 0.9)])

    response = client.get("/search", params={"q": "jon"})

    assert response.status_code == 200
    assert [result["type"] for result in response.json()] == ["client", "document"]
    assert [result["score"] for result in response.json()] == [0.4, 0.9]


def test_search_rejects_url_encoded_blank_query(client: TestClient) -> None:
    response = client.get("/search?q=%20%20%20")

    assert response.status_code == 422


def test_search_returns_empty_list_when_nothing_matches(
    client: TestClient,
    monkeypatch,
) -> None:
    monkeypatch.setattr(api_module, "search_clients_ilike", lambda *_: [])
    monkeypatch.setattr(api_module, "search_clients_trgm", lambda *_: [])
    monkeypatch.setattr(api_module, "search_documents", lambda *_: [])

    response = client.get("/search", params={"q": "no matches"})

    assert response.status_code == 200
    assert response.json() == []
