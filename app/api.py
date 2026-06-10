import uuid
from typing import Annotated, cast

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.database import get_db
from app.embeddings import (
    EmbeddingModel,
    generate_document_embedding,
    generate_query_embedding,
)
from app.models import Client, Document
from app.schemas import (
    ClientCreate,
    ClientResponse,
    ClientSearchResult,
    DocumentCreate,
    DocumentResponse,
    DocumentSearchResult,
    DocumentSummaryResponse,
    SearchResult,
)
from app.search import (
    DEFAULT_SEARCH_RESULT_LIMIT,
    MAX_SEARCH_RESULT_LIMIT,
    search_clients_ilike,
    search_clients_trgm,
    search_documents,
)
from app.security import require_api_key
from app.summaries import get_summary_provider

router = APIRouter(dependencies=[Depends(require_api_key)])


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


@router.post(
    "/clients/{id}/documents",
    response_model=DocumentResponse,
    status_code=status.HTTP_201_CREATED,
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
    embedding = generate_document_embedding(embedding_model, payload.content)
    document = Document(client_id=id, embedding=embedding, **payload.model_dump())
    db.add(document)
    db.commit()
    db.refresh(document)
    return document


@router.get(
    "/documents/{id}/summary",
    response_model=DocumentSummaryResponse,
    summary="Get or generate a document summary",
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

    document.summary = provider.summarise(document.content)
    db.commit()
    return DocumentSummaryResponse(summary=document.summary)


@router.get(
    "/search",
    response_model=list[SearchResult],
    summary="Search clients and documents",
    description=(
        "Runs case-insensitive substring and trigram searches across client fields, plus "
        "semantic vector search across document content. ILIKE client matches score 1.0; "
        "trigram-only clients use their trigram score, and documents use cosine similarity. "
        "Results place clients before documents and sort each group by descending score. "
        "This keeps client lookup prominent and avoids directly comparing scores produced "
        "by different retrieval methods. Document results include a summary only when one "
        "has previously been generated through the summary endpoint; searching never "
        "triggers summary generation."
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
    limit: Annotated[
        int,
        Query(
            ge=1,
            le=MAX_SEARCH_RESULT_LIMIT,
            description="Maximum number of merged results to return.",
        ),
    ] = DEFAULT_SEARCH_RESULT_LIMIT,
    db: Session = Depends(get_db),
) -> list[SearchResult]:
    query = q.strip()
    if not query:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Search query must not be blank",
        )

    embedding_model = cast(EmbeddingModel, request.app.state.embedding_model)
    query_embedding = generate_query_embedding(embedding_model, query)

    ilike_clients = search_clients_ilike(db, query, limit)
    client_results = [
        ClientSearchResult(
            type="client",
            score=1.0,
            **ClientResponse.model_validate(client).model_dump(),
        )
        for client in ilike_clients
    ]
    ilike_client_ids = {client.id for client in ilike_clients}
    client_results.extend(
        ClientSearchResult(
            type="client",
            score=similarity,
            **ClientResponse.model_validate(client).model_dump(),
        )
        for client, similarity in search_clients_trgm(db, query, limit)
        if client.id not in ilike_client_ids
    )
    document_results = [
        DocumentSearchResult(
            type="document",
            score=similarity,
            **DocumentResponse.model_validate(document).model_dump(),
        )
        for document, similarity in search_documents(db, query_embedding, limit)
    ]

    return sorted(
        [*client_results, *document_results],
        key=lambda result: (
            0 if result.type == "client" else 1,
            -result.score,
        ),
    )[:limit]
