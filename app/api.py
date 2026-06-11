import uuid
from typing import Annotated, cast

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response, status
from sqlalchemy import delete
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.orm import Session

from app.config import Settings, get_settings
from app.database import get_db
from app.embeddings import (
    EmbeddingModel,
    generate_document_embeddings,
    generate_query_embedding,
)
from app.models import Client, Document, DocumentChunk
from app.schemas import (
    ClientCreate,
    ClientResponse,
    ClientSearchResult,
    DataResetResource,
    DataResetResponse,
    DocumentCreate,
    DocumentResponse,
    DocumentSearchResult,
    DocumentSummaryResponse,
    SearchResult,
)
from app.search import (
    DEFAULT_SEARCH_RESULT_LIMIT_PER_TYPE,
    MAX_SEARCH_RESULT_LIMIT_PER_TYPE,
    search_clients_ilike,
    search_clients_trgm,
    search_documents,
)
from app.security import require_api_key
from app.summaries import (
    SummaryProviderAuthenticationError,
    SummaryProviderError,
    SummaryProviderResponseError,
    SummaryProviderUnavailableError,
    get_summary_provider,
    validate_summary,
)

router = APIRouter(dependencies=[Depends(require_api_key)])


def require_test_deletion_enabled(
    settings: Annotated[Settings, Depends(get_settings)],
) -> None:
    if not settings.enable_test_deletion:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Test deletion endpoints are disabled",
        )


@router.post("/clients", response_model=ClientResponse, status_code=status.HTTP_201_CREATED)
def create_client(payload: ClientCreate, db: Session = Depends(get_db)) -> Client:
    client = Client(**payload.model_dump())
    db.add(client)

    try:
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="A client with this email already exists",
        ) from exc

    db.refresh(client)
    return client


@router.delete(
    "/clients/{id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete a client and their documents",
    dependencies=[Depends(require_test_deletion_enabled)],
)
def delete_client(id: uuid.UUID, db: Session = Depends(get_db)) -> Response:
    client = db.get(Client, id)
    if client is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Client not found",
        )

    db.delete(client)
    db.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post(
    "/clients/{id}/documents",
    response_model=DocumentResponse,
    status_code=status.HTTP_201_CREATED,
    description=(
        "Stores the document and creates a title embedding plus overlapping token-based "
        "passage embeddings. Chunking prevents long content from being silently truncated "
        "by the embedding model."
    ),
)
def create_document(
    id: uuid.UUID,
    payload: DocumentCreate,
    request: Request,
    db: Session = Depends(get_db),
) -> Document:
    if db.get(Client, id) is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Client not found",
        )

    embedding_model = cast(EmbeddingModel, request.app.state.embedding_model)
    title_embedding, embedded_chunks = generate_document_embeddings(
        embedding_model,
        payload.title,
        payload.content,
    )
    document = Document(
        client_id=id,
        title_embedding=title_embedding,
        chunks=[
            DocumentChunk(position=position, content=content, embedding=embedding)
            for position, (content, embedding) in enumerate(embedded_chunks)
        ],
        **payload.model_dump(),
    )
    db.add(document)
    db.commit()
    db.refresh(document)
    return document


@router.delete(
    "/documents/{id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete a document",
    dependencies=[Depends(require_test_deletion_enabled)],
)
def delete_document(id: uuid.UUID, db: Session = Depends(get_db)) -> Response:
    document = db.get(Document, id)
    if document is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found",
        )

    db.delete(document)
    db.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get(
    "/documents/{id}/summary",
    response_model=DocumentSummaryResponse,
    summary="Get or generate a document summary",
    responses={
        404: {"description": "Document not found"},
        502: {"description": "Summary provider returned an error or unusable response"},
        503: {"description": "Summary provider is unavailable or not configured"},
    },
    description=(
        "Returns the document's cached summary when available. Otherwise, generates a "
        "summary using the configured LLM provider, stores it on the document, and returns "
        "it. Summaries are generated on demand rather than during ingestion to avoid LLM "
        "latency and cost for documents whose summaries may never be requested."
    ),
)
def get_document_summary(
    id: uuid.UUID,
    db: Session = Depends(get_db),
) -> DocumentSummaryResponse:
    document = db.get(Document, id)
    if document is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found",
        )

    if document.summary is not None:
        return DocumentSummaryResponse(summary=document.summary)

    provider = get_summary_provider()
    if provider is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="No LLM provider configured",
        )

    try:
        summary = validate_summary(provider.summarise(document.content))
    except SummaryProviderUnavailableError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Summary provider temporarily unavailable",
        ) from exc
    except SummaryProviderAuthenticationError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Summary provider authentication failed",
        ) from exc
    except SummaryProviderResponseError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Summary provider returned an empty response",
        ) from exc
    except SummaryProviderError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Summary provider request failed",
        ) from exc

    document.summary = summary
    try:
        db.commit()
    except SQLAlchemyError as exc:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to persist document summary",
        ) from exc
    return DocumentSummaryResponse(summary=document.summary)


@router.delete(
    "/admin/data",
    response_model=DataResetResponse,
    summary="Clear test data",
    dependencies=[Depends(require_test_deletion_enabled)],
    description=(
        "Destructive testing utility, disabled unless ENABLE_TEST_DELETION=true. Clearing "
        "documents preserves clients. Clearing clients also removes their documents; "
        "the all option currently has the same effect and is retained for future data types."
    ),
)
def reset_data(
    resource: Annotated[DataResetResource, Query(description="Data type to clear.")],
    confirm: Annotated[
        bool,
        Query(description="Must be true to confirm this destructive operation."),
    ],
    db: Session = Depends(get_db),
) -> DataResetResponse:
    if not confirm:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Set confirm=true to clear data",
        )

    documents_deleted = 0
    clients_deleted = 0

    if resource in {DataResetResource.DOCUMENTS, DataResetResource.CLIENTS, DataResetResource.ALL}:
        document_result = db.execute(delete(Document))
        documents_deleted = document_result.rowcount

    if resource in {DataResetResource.CLIENTS, DataResetResource.ALL}:
        client_result = db.execute(delete(Client))
        clients_deleted = client_result.rowcount

    db.commit()
    return DataResetResponse(
        clients_deleted=clients_deleted,
        documents_deleted=documents_deleted,
    )


@router.get(
    "/search",
    response_model=list[SearchResult],
    summary="Search clients and documents",
    description=(
        "Runs case-insensitive substring and trigram searches across client fields, plus "
        "semantic vector search across document titles and content chunks. Each document "
        "appears once, scored by its strongest matching title or chunk. ILIKE client matches "
        "score 1.0; trigram-only clients use their trigram score, and documents use cosine "
        "similarity. "
        "Results place clients before documents and sort each group by descending score. "
        "This keeps client lookup prominent and avoids directly comparing scores produced "
        "by different retrieval methods. Client and document limits are independent, so "
        "the default response can contain up to 25 of each type. Setting either limit to "
        "zero skips that search path. Document results include a summary only when one has "
        "previously been generated through the summary endpoint; searching never triggers "
        "summary generation."
    ),
)
def search(
    request: Request,
    q: Annotated[
        str,
        Query(
            min_length=1,
            max_length=200,
            description="Text to match against client fields and document content.",
        ),
    ],
    client_limit: Annotated[
        int,
        Query(
            ge=0,
            le=MAX_SEARCH_RESULT_LIMIT_PER_TYPE,
            description="Maximum number of client results. Set to 0 to skip client search.",
        ),
    ] = DEFAULT_SEARCH_RESULT_LIMIT_PER_TYPE,
    document_limit: Annotated[
        int,
        Query(
            ge=0,
            le=MAX_SEARCH_RESULT_LIMIT_PER_TYPE,
            description=(
                "Maximum number of document results. Set to 0 to skip document search."
            ),
        ),
    ] = DEFAULT_SEARCH_RESULT_LIMIT_PER_TYPE,
    db: Session = Depends(get_db),
) -> list[SearchResult]:
    query = q.strip()
    if not query:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Search query must not be blank",
        )

    client_results: list[ClientSearchResult] = []
    if client_limit:
        ilike_clients = search_clients_ilike(db, query, client_limit)
        client_results = [
            ClientSearchResult(
                type="client",
                score=1.0,
                **ClientResponse.model_validate(client).model_dump(),
            )
            for client in ilike_clients
        ]
        ilike_client_ids = {client.id for client in ilike_clients}
        if len(ilike_clients) < client_limit:
            client_results.extend(
                ClientSearchResult(
                    type="client",
                    score=similarity,
                    **ClientResponse.model_validate(client).model_dump(),
                )
                for client, similarity in search_clients_trgm(db, query, client_limit)
                if client.id not in ilike_client_ids
            )
        client_results.sort(key=lambda result: -result.score)
        client_results = client_results[:client_limit]

    document_results: list[DocumentSearchResult] = []
    if document_limit:
        embedding_model = cast(EmbeddingModel, request.app.state.embedding_model)
        query_embedding = generate_query_embedding(embedding_model, query)
        document_results = [
            DocumentSearchResult(
                type="document",
                score=similarity,
                **DocumentResponse.model_validate(document).model_dump(),
            )
            for document, similarity in search_documents(
                db,
                query_embedding,
                document_limit,
            )
        ]
        document_results.sort(key=lambda result: -result.score)
        document_results = document_results[:document_limit]

    return [
        *client_results,
        *document_results,
    ]
