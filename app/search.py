from sqlalchemy import Select, func, or_, select, text
from sqlalchemy.orm import Session

from app.models import Client, Document, DocumentChunk

DEFAULT_SEARCH_RESULT_LIMIT_PER_TYPE = 25
MAX_SEARCH_RESULT_LIMIT_PER_TYPE = 100

# Applied independently to title and passage vectors. The strongest matching vector becomes
# the document score; tune this against a representative labelled dataset in production.
DOCUMENT_SIMILARITY_THRESHOLD = 0.55
# Slightly below PostgreSQL's default so common short-name omissions such as
# "Jon" -> "John" (similarity ~0.286) remain discoverable without admitting
# substantially weaker matches such as "Jon" -> "Jordan" (~0.222).
CLIENT_TRIGRAM_SIMILARITY_THRESHOLD = 0.25
# pgvector defaults hnsw.ef_search to 40. Keep at least that candidate pool, while
# increasing it for larger requested result sets to reduce the chance of missed neighbors.
PGVECTOR_DEFAULT_HNSW_EF_SEARCH = 40
DOCUMENT_VECTOR_CANDIDATE_MULTIPLIER = 5
MAX_DOCUMENT_VECTOR_CANDIDATES = 500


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


def title_document_search_statement(
    query_embedding: list[float],
    candidate_limit: int,
) -> Select[tuple[Document, float]]:
    distance = Document.title_embedding.cosine_distance(query_embedding)
    similarity = (1 - distance).label("similarity")
    return (
        select(Document, similarity)
        .where(
            Document.title_embedding.is_not(None),
            distance <= 1 - DOCUMENT_SIMILARITY_THRESHOLD,
        )
        .order_by(distance)
        .limit(candidate_limit)
    )


def chunk_document_search_statement(
    query_embedding: list[float],
    candidate_limit: int,
) -> Select[tuple[Document, float]]:
    distance = DocumentChunk.embedding.cosine_distance(query_embedding)
    similarity = (1 - distance).label("similarity")
    return (
        select(Document, similarity)
        .join(DocumentChunk)
        .where(
            distance <= 1 - DOCUMENT_SIMILARITY_THRESHOLD,
        )
        .order_by(distance)
        .limit(candidate_limit)
    )


def search_documents(
    db: Session,
    query_embedding: list[float],
    limit: int,
) -> list[tuple[Document, float]]:
    candidate_limit = min(
        max(limit * DOCUMENT_VECTOR_CANDIDATE_MULTIPLIER, PGVECTOR_DEFAULT_HNSW_EF_SEARCH),
        MAX_DOCUMENT_VECTOR_CANDIDATES,
    )
    db.execute(
        text("SELECT set_config('hnsw.ef_search', :ef_search, true)"),
        {"ef_search": str(candidate_limit)},
    )
    # Distance filtering happens after an approximate scan; strict iterative scans continue
    # searching when needed while preserving exact distance order.
    db.execute(text("SELECT set_config('hnsw.iterative_scan', 'strict_order', true)"))
    title_rows = db.execute(
        title_document_search_statement(query_embedding, candidate_limit)
    )
    chunk_rows = db.execute(
        chunk_document_search_statement(query_embedding, candidate_limit)
    )

    # Title and passage hits collapse to one document using the strongest vector score.
    results_by_document = {}
    for document, similarity in [*title_rows, *chunk_rows]:
        score = float(similarity)
        current = results_by_document.get(document.id)
        if current is None or score > current[1]:
            results_by_document[document.id] = (document, score)

    return sorted(
        results_by_document.values(),
        key=lambda result: (-result[1], result[0].id),
    )[:limit]
