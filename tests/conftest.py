# ruff: noqa: E402

import os
import subprocess
import sys
from collections.abc import Generator

TEST_API_KEY = "test-api-key-that-is-at-least-32-characters-long"
os.environ.setdefault("API_KEY", TEST_API_KEY)

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker
from testcontainers.postgres import PostgresContainer

import app.main as main_module
from app.config import Settings, get_settings
from app.database import get_db
from app.embeddings import EMBEDDING_DIMENSIONS
from app.main import app


class FakeEmbeddingResult(list):
    def tolist(self) -> list[float] | list[list[float]]:
        return list(self)


class FakeTokenizer:
    def __init__(self) -> None:
        self.tokens: list[str] = []

    def encode(
        self,
        content: str,
        *,
        add_special_tokens: bool,
        verbose: bool,
    ) -> list[int]:
        del add_special_tokens, verbose
        start = len(self.tokens)
        words = content.split()
        self.tokens.extend(words)
        return list(range(start, start + len(words)))

    def decode(
        self,
        token_ids: list[int],
        *,
        skip_special_tokens: bool,
        clean_up_tokenization_spaces: bool,
    ) -> str:
        del skip_special_tokens, clean_up_tokenization_spaces
        return " ".join(self.tokens[token_id] for token_id in token_ids)


class FakeEmbeddingModel:
    def __init__(self) -> None:
        self.calls: list[tuple[str | list[str], bool]] = []
        self.tokenizer = FakeTokenizer()

    def encode(
        self,
        content: str | list[str],
        *,
        normalize_embeddings: bool,
    ) -> FakeEmbeddingResult:
        self.calls.append((content, normalize_embeddings))
        if isinstance(content, str):
            return FakeEmbeddingResult([0.5] * EMBEDDING_DIMENSIONS)
        return FakeEmbeddingResult(
            [[0.5] * EMBEDDING_DIMENSIONS for _ in content]
        )


@pytest.fixture
def embedding_model(monkeypatch: pytest.MonkeyPatch) -> FakeEmbeddingModel:
    model = FakeEmbeddingModel()
    monkeypatch.setattr(main_module, "load_embedding_model", lambda: model)
    return model


@pytest.fixture(scope="session")
def postgres_url() -> Generator[str, None, None]:
    with PostgresContainer(
        image="pgvector/pgvector:0.8.2-pg17-trixie",
        username="postgres",
        password="postgres",
        dbname="nevis_test",
        driver="psycopg",
    ) as postgres:
        database_url = postgres.get_connection_url()
        migration_env = {
            **os.environ,
            "DATABASE_URL": database_url,
            "API_KEY": TEST_API_KEY,
        }
        subprocess.run(
            [sys.executable, "-m", "alembic", "upgrade", "head"],
            check=True,
            env=migration_env,
        )
        yield database_url


@pytest.fixture(scope="session")
def postgres_engine(postgres_url: str) -> Generator[Engine, None, None]:
    engine = create_engine(postgres_url, pool_pre_ping=True)
    yield engine
    engine.dispose()


@pytest.fixture(scope="session")
def test_session_factory(postgres_engine: Engine) -> sessionmaker[Session]:
    return sessionmaker(bind=postgres_engine, expire_on_commit=False)


@pytest.fixture
def db_session(
    postgres_engine: Engine,
    test_session_factory: sessionmaker[Session],
) -> Generator[Session, None, None]:
    with test_session_factory() as session:
        yield session

    with postgres_engine.begin() as connection:
        connection.execute(text("TRUNCATE TABLE documents, clients RESTART IDENTITY CASCADE"))


@pytest.fixture
def client(
    db_session: Session,
    test_session_factory: sessionmaker[Session],
    embedding_model: FakeEmbeddingModel,
) -> Generator[TestClient, None, None]:
    def override_get_db() -> Generator[Session, None, None]:
        with test_session_factory() as session:
            yield session

    app.dependency_overrides[get_db] = override_get_db
    with TestClient(app, headers={"X-API-Key": TEST_API_KEY}) as test_client:
        yield test_client
    app.dependency_overrides.clear()


@pytest.fixture
def data_reset_client(client: TestClient) -> Generator[TestClient, None, None]:
    settings = Settings(
        api_key=TEST_API_KEY,
        database_url="postgresql+psycopg://unused",
        enable_test_deletion=True,
    )
    app.dependency_overrides[get_settings] = lambda: settings
    yield client
    app.dependency_overrides.pop(get_settings, None)
