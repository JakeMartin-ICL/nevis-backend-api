from fastapi.testclient import TestClient


def test_business_endpoint_rejects_missing_api_key(client: TestClient) -> None:
    api_key = client.headers.pop("X-API-Key")
    try:
        response = client.get("/search", params={"q": "client"})
    finally:
        client.headers["X-API-Key"] = api_key

    assert response.status_code == 401
    assert response.json() == {"detail": "Invalid or missing API key"}


def test_business_endpoint_rejects_invalid_api_key(client: TestClient) -> None:
    response = client.get(
        "/search",
        params={"q": "client"},
        headers={"X-API-Key": "wrong-key"},
    )

    assert response.status_code == 401


def test_health_and_documentation_remain_public(client: TestClient) -> None:
    api_key = client.headers.pop("X-API-Key")
    try:
        health_response = client.get("/health")
        docs_response = client.get("/docs")
        openapi_response = client.get("/openapi.json")
    finally:
        client.headers["X-API-Key"] = api_key

    assert health_response.status_code == 200
    assert docs_response.status_code == 200
    assert openapi_response.status_code == 200
    assert openapi_response.json()["components"]["securitySchemes"]["API key"] == {
        "type": "apiKey",
        "description": "API key configured by the service operator.",
        "in": "header",
        "name": "X-API-Key",
    }
