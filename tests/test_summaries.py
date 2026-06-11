import uuid
from types import SimpleNamespace

import anthropic
import httpx
import openai
import pytest
from fastapi.testclient import TestClient
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

import app.api as api_module
import app.summaries as summaries_module
from app.models import Client, Document
from app.summaries import (
    ANTHROPIC_SUMMARY_MODEL,
    OPENAI_SUMMARY_MODEL,
    AnthropicSummaryProvider,
    OpenAISummaryProvider,
    SummaryProviderAuthenticationError,
    SummaryProviderError,
    SummaryProviderResponseError,
    SummaryProviderUnavailableError,
)


class FakeSummaryProvider:
    def __init__(self, summary: str) -> None:
        self.summary = summary
        self.calls: list[str] = []

    def summarise(self, content: str) -> str:
        self.calls.append(content)
        return self.summary


class FailingSummaryProvider:
    def __init__(self, error: SummaryProviderError) -> None:
        self.error = error

    def summarise(self, content: str) -> str:
        del content
        raise self.error


def failing_client(api_name: str, error: Exception) -> SimpleNamespace:
    def create(**kwargs):
        del kwargs
        raise error

    return SimpleNamespace(**{api_name: SimpleNamespace(create=create)})


def timeout_error(error_type):
    return error_type(httpx.Request("POST", "https://provider.example"))


def status_error(error_type, status_code: int):
    request = httpx.Request("POST", "https://provider.example")
    response = httpx.Response(status_code, request=request)
    return error_type("Provider error", response=response, body=None)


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


@pytest.mark.parametrize(
    ("error", "status_code", "detail"),
    [
        (
            SummaryProviderUnavailableError(),
            503,
            "Summary provider temporarily unavailable",
        ),
        (
            SummaryProviderAuthenticationError(),
            502,
            "Summary provider authentication failed",
        ),
        (
            SummaryProviderError(),
            502,
            "Summary provider request failed",
        ),
    ],
)
def test_summary_maps_provider_failures_to_http_responses(
    client: TestClient,
    db_session: Session,
    monkeypatch,
    error: SummaryProviderError,
    status_code: int,
    detail: str,
) -> None:
    document = add_document(db_session)
    monkeypatch.setattr(
        api_module,
        "get_summary_provider",
        lambda: FailingSummaryProvider(error),
    )

    response = client.get(f"/documents/{document.id}/summary")

    assert response.status_code == status_code
    assert response.json() == {"detail": detail}
    db_session.refresh(document)
    assert document.summary is None


def test_summary_rejects_empty_provider_output(
    client: TestClient,
    db_session: Session,
    monkeypatch,
) -> None:
    document = add_document(db_session)
    monkeypatch.setattr(
        api_module,
        "get_summary_provider",
        lambda: FakeSummaryProvider("   "),
    )

    response = client.get(f"/documents/{document.id}/summary")

    assert response.status_code == 502
    assert response.json() == {"detail": "Summary provider returned an empty response"}
    db_session.refresh(document)
    assert document.summary is None


def test_summary_rolls_back_when_persistence_fails(
    client: TestClient,
    db_session: Session,
    monkeypatch,
) -> None:
    document = add_document(db_session)
    provider = FakeSummaryProvider("Generated summary.")
    rollback_calls: list[Session] = []
    original_rollback = Session.rollback

    def fail_commit(session: Session) -> None:
        raise SQLAlchemyError("Database unavailable")

    def track_rollback(session: Session) -> None:
        rollback_calls.append(session)
        original_rollback(session)

    monkeypatch.setattr(api_module, "get_summary_provider", lambda: provider)
    monkeypatch.setattr(Session, "commit", fail_commit)
    monkeypatch.setattr(Session, "rollback", track_rollback)

    response = client.get(f"/documents/{document.id}/summary")

    assert response.status_code == 500
    assert response.json() == {"detail": "Failed to persist document summary"}
    assert len(rollback_calls) == 1
    db_session.refresh(document)
    assert document.summary is None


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
    ("provider_type", "api_name", "error", "expected_error"),
    [
        (
            OpenAISummaryProvider,
            "responses",
            timeout_error(openai.APITimeoutError),
            SummaryProviderUnavailableError,
        ),
        (
            OpenAISummaryProvider,
            "responses",
            status_error(openai.RateLimitError, 429),
            SummaryProviderUnavailableError,
        ),
        (
            OpenAISummaryProvider,
            "responses",
            status_error(openai.AuthenticationError, 401),
            SummaryProviderAuthenticationError,
        ),
        (
            AnthropicSummaryProvider,
            "messages",
            timeout_error(anthropic.APITimeoutError),
            SummaryProviderUnavailableError,
        ),
        (
            AnthropicSummaryProvider,
            "messages",
            status_error(anthropic.RateLimitError, 429),
            SummaryProviderUnavailableError,
        ),
        (
            AnthropicSummaryProvider,
            "messages",
            status_error(anthropic.AuthenticationError, 401),
            SummaryProviderAuthenticationError,
        ),
    ],
)
def test_summary_providers_translate_sdk_errors(
    provider_type,
    api_name: str,
    error: Exception,
    expected_error: type[SummaryProviderError],
) -> None:
    provider = provider_type("unused", client=failing_client(api_name, error))

    with pytest.raises(expected_error):
        provider.summarise("Document content")


@pytest.mark.parametrize(
    ("provider",),
    [
        (
            OpenAISummaryProvider(
                "unused",
                client=SimpleNamespace(
                    responses=SimpleNamespace(
                        create=lambda **kwargs: SimpleNamespace(output_text="  ")
                    )
                ),
            ),
        ),
        (
            AnthropicSummaryProvider(
                "unused",
                client=SimpleNamespace(
                    messages=SimpleNamespace(
                        create=lambda **kwargs: SimpleNamespace(content=[])
                    )
                ),
            ),
        ),
    ],
)
def test_summary_providers_reject_empty_responses(provider) -> None:
    with pytest.raises(SummaryProviderResponseError):
        provider.summarise("Document content")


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
