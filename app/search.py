from sqlalchemy import Select, func, or_, select, text
from sqlalchemy.orm import Session

from app.models import Client, Document

DEFAULT_SEARCH_RESULT_LIMIT_PER_TYPE = 25
MAX_SEARCH_RESULT_LIMIT_PER_TYPE = 100

# Calibrated to retain "address proof" -> "utility bill" (~0.59) while rejecting
# unrelated samples (<0.47). This should be tuned against representative production data.
DOCUMENT_SIMILARITY_THRESHOLD = 0.55
# Slightly below PostgreSQL's default so common short-name omissions such as
# "Jon" -> "John" (similarity ~0.286) remain discoverable without admitting
# substantially weaker matches such as "Jon" -> "Jordan" (~0.222).
CLIENT_TRIGRAM_SIMILARITY_THRESHOLD = 0.25
# pgvector defaults hnsw.ef_search to 40. Keep at least that candidate pool, while
# increasing it for larger requested result sets to reduce the chance of missed neighbors.
PGVECTOR_DEFAULT_HNSW_EF_SEARCH = 40


def _escape_like(value: str) -> str:
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _client_similarity(query: str):
    # Use the best matching field so unrelated fields do not dilute a strong identity match.
    return func.greatest(
        func.similarity(Client.email, query),
        func.similarity(Client.first_name, query),
        func.similarity(Client.last_name, query),
        func.similarity(func.coalesce(Client.description, ""), query),
    )


def client_ilike_search_statement(query: str, limit: int) -> Select[tuple[Client]]:
    pattern = f"%{_escape_like(query)}%"
    similarity = _client_similarity(query)
    return (
        select(Client)
        .where(
            or_(
                Client.email.ilike(pattern, escape="\\"),
                Client.first_name.ilike(pattern, escape="\\"),
                Client.last_name.ilike(pattern, escape="\\"),
                Client.description.ilike(pattern, escape="\\"),
            )
        )
        .order_by(similarity.desc(), Client.id)
        .limit(limit)
    )


def search_clients_ilike(db: Session, query: str, limit: int) -> list[Client]:
    return list(db.scalars(client_ilike_search_statement(query, limit)))


def client_trgm_search_statement(
    query: str,
    limit: int,
) -> Select[tuple[Client, float]]:
    similarity = _client_similarity(query).label("similarity")
    return (
        select(Client, similarity)
        .where(
            or_(
                Client.email.bool_op("%")(query),
                Client.first_name.bool_op("%")(query),
                Client.last_name.bool_op("%")(query),
                Client.description.bool_op("%")(query),
            )
        )
        .order_by(similarity.desc(), Client.id)
        .limit(limit)
    )


def search_clients_trgm(
    db: Session,
    query: str,
    limit: int,
) -> list[tuple[Client, float]]:
    db.execute(
        text("SELECT set_config('pg_trgm.similarity_threshold', :threshold, true)"),
        {"threshold": str(CLIENT_TRIGRAM_SIMILARITY_THRESHOLD)},
    )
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
            distance <= 1 - DOCUMENT_SIMILARITY_THRESHOLD,
        )
        .order_by(distance)
        .limit(limit)
    )


def search_documents(
    db: Session,
    query_embedding: list[float],
    limit: int,
) -> list[tuple[Document, float]]:
    db.execute(
        text("SELECT set_config('hnsw.ef_search', :ef_search, true)"),
        {"ef_search": str(max(limit, PGVECTOR_DEFAULT_HNSW_EF_SEARCH))},
    )
    # Distance filtering happens after an approximate scan; strict iterative scans continue
    # searching when needed while preserving exact distance order.
    db.execute(text("SELECT set_config('hnsw.iterative_scan', 'strict_order', true)"))
    rows = db.execute(document_search_statement(query_embedding, limit))
    return [(document, float(similarity)) for document, similarity in rows]
