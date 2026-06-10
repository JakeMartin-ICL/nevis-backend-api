from sqlalchemy import Select, func, or_, select
from sqlalchemy.orm import Session

from app.models import Client, Document

DEFAULT_SEARCH_RESULT_LIMIT = 25
MAX_SEARCH_RESULT_LIMIT = 100

# Calibrated to retain "address proof" -> "utility bill" (~0.59) while rejecting
# unrelated samples (<0.47). This should be tuned against representative production data.
DOCUMENT_SIMILARITY_THRESHOLD = 0.55
CLIENT_TRIGRAM_SIMILARITY_THRESHOLD = 0.3


def _escape_like(value: str) -> str:
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def search_clients_ilike(db: Session, query: str, limit: int) -> list[Client]:
    pattern = f"%{_escape_like(query)}%"
    statement = (
        select(Client)
        .where(
            or_(
                Client.email.ilike(pattern, escape="\\"),
                Client.first_name.ilike(pattern, escape="\\"),
                Client.last_name.ilike(pattern, escape="\\"),
                Client.description.ilike(pattern, escape="\\"),
            )
        )
        .order_by(Client.last_name, Client.first_name, Client.id)
        .limit(limit)
    )
    return list(db.scalars(statement))


def client_trgm_search_statement(
    query: str,
    limit: int,
) -> Select[tuple[Client, float]]:
    # Greatest, rather than average. We don't want to penalise just because someone's 
    # email doesn't match their name.
    similarity = func.greatest(
        func.similarity(Client.email, query),
        func.similarity(Client.first_name, query),
        func.similarity(Client.last_name, query),
        func.similarity(func.coalesce(Client.description, ""), query),
    ).label("similarity")
    return (
        select(Client, similarity)
        .where(similarity >= CLIENT_TRIGRAM_SIMILARITY_THRESHOLD)
        .order_by(similarity.desc(), Client.id)
        .limit(limit)
    )


def search_clients_trgm(
    db: Session,
    query: str,
    limit: int,
) -> list[tuple[Client, float]]:
    rows = db.execute(client_trgm_search_statement(query, limit))
    return [(client, float(similarity)) for client, similarity in rows]


def document_search_statement(
    query_embedding: list[float],
    limit: int,
) -> Select[tuple[Document, float]]:
    distance = Document.embedding.cosine_distance(query_embedding)
    similarity = (1 - distance).label("similarity")
    return (
        select(Document, similarity)
        .where(
            Document.embedding.is_not(None),
            similarity >= DOCUMENT_SIMILARITY_THRESHOLD,
        )
        .order_by(similarity.desc(), Document.id)
        .limit(limit)
    )


def search_documents(
    db: Session,
    query_embedding: list[float],
    limit: int,
) -> list[tuple[Document, float]]:
    rows = db.execute(document_search_statement(query_embedding, limit))
    return [(document, float(similarity)) for document, similarity in rows]
