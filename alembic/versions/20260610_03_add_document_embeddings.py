"""Enable pgvector and add document embeddings.

Revision ID: 20260610_03
Revises: 20260609_02
Create Date: 2026-06-10
"""

from collections.abc import Sequence

import sqlalchemy as sa
from pgvector.sqlalchemy import VECTOR

from alembic import op

revision: str = "20260610_03"
down_revision: str | None = "20260609_02"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

EMBEDDING_DIMENSIONS = 384


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")
    op.add_column(
        "documents",
        sa.Column(
            "embedding",
            VECTOR(EMBEDDING_DIMENSIONS),
            nullable=True,
        ),
    )


def downgrade() -> None:
    op.drop_column("documents", "embedding")
    op.execute("DROP EXTENSION IF EXISTS vector")
