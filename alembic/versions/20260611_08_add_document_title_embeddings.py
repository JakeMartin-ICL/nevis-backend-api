"""Add document title embeddings.

Revision ID: 20260611_08
Revises: 20260611_07
Create Date: 2026-06-11
"""

from collections.abc import Sequence

import sqlalchemy as sa
from pgvector.sqlalchemy import VECTOR

from alembic import op

revision: str = "20260611_08"
down_revision: str | None = "20260611_07"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

EMBEDDING_DIMENSIONS = 384


def upgrade() -> None:
    # Existing rows remain searchable through their passage chunks. Title vectors are
    # populated for newly ingested documents because Alembic should not load the ML model.
    op.add_column(
        "documents",
        sa.Column(
            "title_embedding",
            VECTOR(EMBEDDING_DIMENSIONS),
            nullable=True,
        ),
    )
    with op.get_context().autocommit_block():
        op.execute(
            "CREATE INDEX CONCURRENTLY ix_documents_title_embedding_hnsw "
            "ON documents USING hnsw (title_embedding vector_cosine_ops) "
            "WHERE title_embedding IS NOT NULL"
        )


def downgrade() -> None:
    with op.get_context().autocommit_block():
        op.execute("DROP INDEX CONCURRENTLY ix_documents_title_embedding_hnsw")
    op.drop_column("documents", "title_embedding")
