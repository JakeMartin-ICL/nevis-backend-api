import uuid
from typing import cast

from fastapi import APIRouter, Depends, HTTPException, Request, status
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.database import get_db
from app.embeddings import EmbeddingModel, generate_embedding
from app.models import Client, Document
from app.schemas import ClientCreate, ClientResponse, DocumentCreate, DocumentResponse

router = APIRouter()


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
    embedding = generate_embedding(embedding_model, payload.content)
    document = Document(client_id=id, embedding=embedding, **payload.model_dump())
    db.add(document)
    db.commit()
    db.refresh(document)
    return document
