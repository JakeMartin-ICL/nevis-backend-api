"""Add trigram and vector search indexes.

Revision ID: 20260610_06
Revises: 20260610_05
Create Date: 2026-06-10
"""

from collections.abc import Sequence

from alembic import op

revision: str = "20260610_06"
down_revision: str | None = "20260610_05"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    # Concurrent builds avoid blocking writes when this migration is applied to populated tables.
    with op.get_context().autocommit_block():
        op.execute(
            "CREATE INDEX CONCURRENTLY IF NOT EXISTS ix_clients_email_trgm "
            "ON clients USING gin (email gin_trgm_ops)"
        )
        op.execute(
            "CREATE INDEX CONCURRENTLY IF NOT EXISTS ix_clients_first_name_trgm "
            "ON clients USING gin (first_name gin_trgm_ops)"
        )
        op.execute(
            "CREATE INDEX CONCURRENTLY IF NOT EXISTS ix_clients_last_name_trgm "
            "ON clients USING gin (last_name gin_trgm_ops)"
        )
        op.execute(
            "CREATE INDEX CONCURRENTLY IF NOT EXISTS ix_clients_description_trgm "
            "ON clients USING gin (description gin_trgm_ops)"
        )
        op.execute(
            "CREATE INDEX CONCURRENTLY IF NOT EXISTS ix_documents_embedding_hnsw "
            "ON documents USING hnsw (embedding vector_cosine_ops) "
            "WHERE embedding IS NOT NULL"
        )


def downgrade() -> None:
    with op.get_context().autocommit_block():
        op.execute("DROP INDEX CONCURRENTLY IF EXISTS ix_documents_embedding_hnsw")
        op.execute("DROP INDEX CONCURRENTLY IF EXISTS ix_clients_description_trgm")
        op.execute("DROP INDEX CONCURRENTLY IF EXISTS ix_clients_last_name_trgm")
        op.execute("DROP INDEX CONCURRENTLY IF EXISTS ix_clients_first_name_trgm")
        op.execute("DROP INDEX CONCURRENTLY IF EXISTS ix_clients_email_trgm")
