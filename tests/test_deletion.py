import uuid

from fastapi.testclient import TestClient
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.models import Client, Document, DocumentChunk


def create_client_and_document(client: TestClient, *, email: str) -> tuple[str, str]:
    client_response = client.post(
        "/clients",
        json={
            "first_name": "John",
            "last_name": "Doe",
            "email": email,
        },
    )
    client_id = client_response.json()["id"]
    document_response = client.post(
        f"/clients/{client_id}/documents",
        json={"title": "Address proof", "content": "Utility bill"},
    )
    return client_id, document_response.json()["id"]


def test_delete_document_preserves_its_client(
    data_reset_client: TestClient,
    db_session: Session,
) -> None:
    client_id, document_id = create_client_and_document(
        data_reset_client,
        email="document-delete@example.com",
    )

    response = data_reset_client.delete(f"/documents/{document_id}")

    assert response.status_code == 204
    assert db_session.get(Document, uuid.UUID(document_id)) is None
    assert db_session.get(Client, uuid.UUID(client_id)) is not None
    assert db_session.scalar(select(func.count()).select_from(DocumentChunk)) == 0


def test_delete_client_also_deletes_their_documents(
    data_reset_client: TestClient,
    db_session: Session,
) -> None:
    client_id, document_id = create_client_and_document(
        data_reset_client,
        email="client-delete@example.com",
    )

    response = data_reset_client.delete(f"/clients/{client_id}")

    assert response.status_code == 204
    assert db_session.get(Client, uuid.UUID(client_id)) is None
    assert db_session.get(Document, uuid.UUID(document_id)) is None
    assert db_session.scalar(select(func.count()).select_from(DocumentChunk)) == 0


def test_deletion_endpoints_are_disabled_by_default(client: TestClient) -> None:
    client_id, document_id = create_client_and_document(
        client,
        email="disabled@example.com",
    )
    responses = [
        client.delete(f"/documents/{document_id}"),
        client.delete(f"/clients/{client_id}"),
        client.delete(
            "/admin/data",
            params={"resource": "all", "confirm": "true"},
        ),
    ]

    assert [response.status_code for response in responses] == [403, 403, 403]
    assert all(
        response.json() == {"detail": "Test deletion endpoints are disabled"}
        for response in responses
    )


def test_bulk_reset_requires_explicit_confirmation(
    data_reset_client: TestClient,
    db_session: Session,
) -> None:
    create_client_and_document(data_reset_client, email="keep@example.com")

    response = data_reset_client.delete(
        "/admin/data",
        params={"resource": "all", "confirm": "false"},
    )

    assert response.status_code == 400
    assert response.json() == {"detail": "Set confirm=true to clear data"}
    assert db_session.scalar(select(func.count()).select_from(Client)) == 1
    assert db_session.scalar(select(func.count()).select_from(Document)) == 1


def test_bulk_reset_can_clear_documents_only(
    data_reset_client: TestClient,
    db_session: Session,
) -> None:
    create_client_and_document(data_reset_client, email="first@example.com")
    create_client_and_document(data_reset_client, email="second@example.com")

    response = data_reset_client.delete(
        "/admin/data",
        params={"resource": "documents", "confirm": "true"},
    )

    assert response.status_code == 200
    assert response.json() == {"clients_deleted": 0, "documents_deleted": 2}
    assert db_session.scalar(select(func.count()).select_from(Client)) == 2
    assert db_session.scalar(select(func.count()).select_from(Document)) == 0
    assert db_session.scalar(select(func.count()).select_from(DocumentChunk)) == 0


def test_bulk_reset_clients_also_clears_documents(
    data_reset_client: TestClient,
    db_session: Session,
) -> None:
    create_client_and_document(data_reset_client, email="reset@example.com")

    response = data_reset_client.delete(
        "/admin/data",
        params={"resource": "clients", "confirm": "true"},
    )

    assert response.status_code == 200
    assert response.json() == {"clients_deleted": 1, "documents_deleted": 1}
    assert db_session.scalar(select(func.count()).select_from(Client)) == 0
    assert db_session.scalar(select(func.count()).select_from(Document)) == 0
    assert db_session.scalar(select(func.count()).select_from(DocumentChunk)) == 0
