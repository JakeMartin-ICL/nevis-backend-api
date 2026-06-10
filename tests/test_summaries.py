import uuid
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

import app.api as api_module
import app.summaries as summaries_module
from app.embeddings import EMBEDDING_DIMENSIONS
from app.models import Client, Document
from app.summaries import (
    ANTHROPIC_SUMMARY_MODEL,
    OPENAI_SUMMARY_MODEL,
    AnthropicSummaryProvider,
    OpenAISummaryProvider,
)


class FakeSummaryProvider:
    def __init__(self, summary: str) -> None:
        self.summary = summary
        self.calls: list[str] = []

    def summarise(self, content: str) -> str:
        self.calls.append(content)
        return self.summary


def add_document(db_session: Session, *, summary: str | None = None) -> Document:
    owner = Client(
        id=uuid.uuid4(),
        first_name="John",
        last_name="Doe",
        email=f"{uuid.uuid4()}@example.com",
        social_links=[],
    )
    document = Document(
        id=uuid.uuid4(),
        client_id=owner.id,
        title="Address proof",
        content="Utility bill dated May 2026",
        summary=summary,
        embedding=[0.5] * EMBEDDING_DIMENSIONS,
    )
    db_session.add_all([owner, document])
    db_session.commit()
    return document


def test_summary_for_unknown_document_returns_not_found(client: TestClient) -> None:
    response = client.get(f"/documents/{uuid.uuid4()}/summary")

    assert response.status_code == 404
    assert response.json() == {"detail": "Document not found"}


def test_summary_requires_a_configured_provider(
    client: TestClient,
    db_session: Session,
    monkeypatch,
) -> None:
    document = add_document(db_session)
    monkeypatch.setattr(api_module, "get_summary_provider", lambda: None)

    response = client.get(f"/documents/{document.id}/summary")

    assert response.status_code == 503
    assert response.json() == {"detail": "No LLM provider configured"}


def test_summary_is_generated_and_persisted(
    client: TestClient,
    db_session: Session,
    monkeypatch,
) -> None:
    document = add_document(db_session)
    provider = FakeSummaryProvider("A May 2026 utility bill used as address evidence.")
    monkeypatch.setattr(api_module, "get_summary_provider", lambda: provider)

    response = client.get(f"/documents/{document.id}/summary")

    assert response.status_code == 200
    assert response.json() == {"summary": provider.summary}
    assert provider.calls == ["Utility bill dated May 2026"]
    db_session.refresh(document)
    assert document.summary == provider.summary


def test_summary_returns_cached_value_without_calling_provider(
    client: TestClient,
    db_session: Session,
    monkeypatch,
) -> None:
    document = add_document(db_session, summary="Previously generated summary.")

    def fail_if_called():
        raise AssertionError("provider should not be requested")

    monkeypatch.setattr(api_module, "get_summary_provider", fail_if_called)

    response = client.get(f"/documents/{document.id}/summary")

    assert response.status_code == 200
    assert response.json() == {"summary": "Previously generated summary."}


def test_openai_provider_uses_low_cost_model_and_returns_text() -> None:
    request: dict = {}
    response = SimpleNamespace(output_text=" Concise summary. ")

    def create_response(**kwargs):
        request.update(kwargs)
        return response

    responses = SimpleNamespace(create=create_response)
    client = SimpleNamespace(responses=responses)
    provider = OpenAISummaryProvider("unused", client=client)

    assert provider.summarise("Document content") == "Concise summary."
    assert request["model"] == OPENAI_SUMMARY_MODEL
    assert request["input"] == "Document content"
    assert request["max_output_tokens"] == 200


def test_anthropic_provider_uses_low_cost_model_and_returns_text() -> None:
    request: dict = {}
    message = SimpleNamespace(
        content=[
            SimpleNamespace(type="text", text="Concise "),
            SimpleNamespace(type="text", text="summary."),
        ]
    )

    def create_message(**kwargs):
        request.update(kwargs)
        return message

    messages = SimpleNamespace(create=create_message)
    client = SimpleNamespace(messages=messages)
    provider = AnthropicSummaryProvider("unused", client=client)

    assert provider.summarise("Document content") == "Concise summary."
    assert request["model"] == ANTHROPIC_SUMMARY_MODEL
    assert request["messages"] == [{"role": "user", "content": "Document content"}]
    assert request["max_tokens"] == 200


@pytest.mark.parametrize(
    ("openai_key", "anthropic_key", "expected_provider"),
    [
        ("openai", "anthropic", "openai"),
        (None, "anthropic", "anthropic"),
        (None, None, None),
    ],
)
def test_summary_provider_selection(
    monkeypatch,
    openai_key: str | None,
    anthropic_key: str | None,
    expected_provider: str | None,
) -> None:
    openai_provider = object()
    anthropic_provider = object()
    monkeypatch.setattr(
        summaries_module,
        "get_settings",
        lambda: SimpleNamespace(
            openai_api_key=openai_key,
            anthropic_api_key=anthropic_key,
        ),
    )
    monkeypatch.setattr(
        summaries_module,
        "OpenAISummaryProvider",
        lambda api_key: openai_provider,
    )
    monkeypatch.setattr(
        summaries_module,
        "AnthropicSummaryProvider",
        lambda api_key: anthropic_provider,
    )

    expected = {
        "openai": openai_provider,
        "anthropic": anthropic_provider,
        None: None,
    }[expected_provider]
    assert summaries_module.get_summary_provider() is expected
