"""Move document embeddings into searchable chunks.

Revision ID: 20260611_07
Revises: 20260610_06
Create Date: 2026-06-11
"""

from collections.abc import Sequence

import sqlalchemy as sa
from pgvector.sqlalchemy import VECTOR

from alembic import op

revision: str = "20260611_07"
down_revision: str | None = "20260610_06"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

EMBEDDING_DIMENSIONS = 384


def upgrade() -> None:
    op.create_table(
        "document_chunks",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("document_id", sa.Uuid(), nullable=False),
        sa.Column("position", sa.Integer(), nullable=False),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("embedding", VECTOR(EMBEDDING_DIMENSIONS), nullable=False),
        sa.ForeignKeyConstraint(["document_id"], ["documents.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint(
            "document_id",
            "position",
            name="uq_document_chunks_document_id_position",
        ),
    )
    op.create_index(
        op.f("ix_document_chunks_document_id"),
        "document_chunks",
        ["document_id"],
        unique=False,
    )

    # Alembic should not load the ML model. Preserve each existing vector as one legacy
    # chunk; deployments with existing long documents can re-ingest them to gain full chunking.
    op.execute(
        """
        INSERT INTO document_chunks (id, document_id, position, content, embedding)
        SELECT id, id, 0, content, embedding
        FROM documents
        WHERE embedding IS NOT NULL
        """
    )
    with op.get_context().autocommit_block():
        op.execute("DROP INDEX CONCURRENTLY ix_documents_embedding_hnsw")
        op.execute(
            "CREATE INDEX CONCURRENTLY ix_document_chunks_embedding_hnsw "
            "ON document_chunks USING hnsw (embedding vector_cosine_ops)"
        )

    op.drop_column("documents", "embedding")


def downgrade() -> None:
    op.add_column(
        "documents",
        sa.Column("embedding", VECTOR(EMBEDDING_DIMENSIONS), nullable=True),
    )
    op.execute(
        """
        UPDATE documents
        SET embedding = document_chunks.embedding
        FROM document_chunks
        WHERE document_chunks.document_id = documents.id
          AND document_chunks.position = 0
        """
    )

    with op.get_context().autocommit_block():
        op.execute("DROP INDEX CONCURRENTLY ix_document_chunks_embedding_hnsw")
        op.execute(
            "CREATE INDEX CONCURRENTLY ix_documents_embedding_hnsw "
            "ON documents USING hnsw (embedding vector_cosine_ops) "
            "WHERE embedding IS NOT NULL"
        )

    op.drop_index(op.f("ix_document_chunks_document_id"), table_name="document_chunks")
    op.drop_table("document_chunks")
