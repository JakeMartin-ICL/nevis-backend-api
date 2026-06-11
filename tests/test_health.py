from fastapi.testclient import TestClient
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session


def test_health_checks_postgres_without_api_key(client: TestClient) -> None:
    api_key = client.headers.pop("X-API-Key")
    try:
        response = client.get("/health")
    finally:
        client.headers["X-API-Key"] = api_key

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_health_returns_unavailable_when_postgres_query_fails(
    client: TestClient,
    monkeypatch,
) -> None:
    def fail_execute(*args, **kwargs):
        del args, kwargs
        raise OperationalError("SELECT 1", {}, Exception("connection refused"))

    monkeypatch.setattr(Session, "execute", fail_execute)

    response = client.get("/health")

    assert response.status_code == 503
    assert response.json() == {"detail": "Database unavailable"}
