from fastapi.testclient import TestClient


def test_create_client(client: TestClient) -> None:
    response = client.post(
        "/clients",
        json={
            "first_name": "John",
            "last_name": "Doe",
            "email": "John.Doe@NevisWealth.com",
            "description": "Long-standing client",
            "social_links": ["https://www.linkedin.com/in/john-doe"],
        },
    )

    assert response.status_code == 201
    assert response.json() == {
        "id": response.json()["id"],
        "first_name": "John",
        "last_name": "Doe",
        "email": "john.doe@neviswealth.com",
        "description": "Long-standing client",
        "social_links": ["https://www.linkedin.com/in/john-doe"],
    }


def test_duplicate_client_email_returns_conflict(client: TestClient) -> None:
    payload = {
        "first_name": "John",
        "last_name": "Doe",
        "email": "john.doe@neviswealth.com",
    }

    assert client.post("/clients", json=payload).status_code == 201
    response = client.post("/clients", json=payload)

    assert response.status_code == 409
    assert response.json() == {"detail": "A client with this email already exists"}


def test_create_client_rejects_missing_required_field(client: TestClient) -> None:
    response = client.post(
        "/clients",
        json={"first_name": "John", "last_name": "Doe"},
    )

    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", "email"]
