# ruff: noqa: E402

import os
from collections.abc import Generator
from difflib import SequenceMatcher

TEST_API_KEY = "test-api-key-that-is-at-least-32-characters-long"
os.environ.setdefault("API_KEY", TEST_API_KEY)

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

import app.main as main_module
from app.config import Settings, get_settings
from app.database import Base, get_db
from app.embeddings import EMBEDDING_DIMENSIONS
from app.main import app


class FakeVector(list[float]):
    def tolist(self) -> list[float]:
        return list(self)


class FakeEmbeddingModel:
    def __init__(self) -> None:
        self.calls: list[tuple[str, bool]] = []

    def encode(self, content: str, *, normalize_embeddings: bool) -> FakeVector:
        self.calls.append((content, normalize_embeddings))
        return FakeVector([0.5] * EMBEDDING_DIMENSIONS)


@pytest.fixture
def embedding_model(monkeypatch: pytest.MonkeyPatch) -> FakeEmbeddingModel:
    model = FakeEmbeddingModel()
    monkeypatch.setattr(main_module, "load_embedding_model", lambda: model)
    return model


@pytest.fixture
def db_session() -> Generator[Session, None, None]:
    # Share one in-memory SQLite connection across TestClient threads for fast, isolated API tests.
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    @event.listens_for(engine, "connect")
    def register_search_functions(dbapi_connection, _) -> None:
        # Approximate PostgreSQL helpers closely enough to execute search SQL in SQLite tests.
        dbapi_connection.create_function(
            "similarity",
            2,
            lambda left, right: SequenceMatcher(
                None,
                (left or "").lower(),
                (right or "").lower(),
            ).ratio(),
        )
        dbapi_connection.create_function("greatest", -1, max)

    Base.metadata.create_all(engine)
    session_factory = sessionmaker(bind=engine, expire_on_commit=False)

    with session_factory() as session:
        yield session

    Base.metadata.drop_all(engine)
    engine.dispose()


@pytest.fixture
def client(
    db_session: Session,
    embedding_model: FakeEmbeddingModel,
) -> Generator[TestClient, None, None]:
    def override_get_db() -> Generator[Session, None, None]:
        yield db_session

    app.dependency_overrides[get_db] = override_get_db
    with TestClient(app, headers={"X-API-Key": TEST_API_KEY}) as test_client:
        yield test_client
    app.dependency_overrides.clear()


@pytest.fixture
def data_reset_client(client: TestClient) -> Generator[TestClient, None, None]:
    settings = Settings(
        api_key=TEST_API_KEY,
        database_url="sqlite://",
        enable_test_deletion=True,
    )
    app.dependency_overrides[get_settings] = lambda: settings
    yield client
    app.dependency_overrides.pop(get_settings, None)
