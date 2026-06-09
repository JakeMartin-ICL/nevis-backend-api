import uuid
from datetime import datetime

from fastapi.testclient import TestClient


def test_create_document_for_client(client: TestClient) -> None:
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
        "created_at": created_at,
    }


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
