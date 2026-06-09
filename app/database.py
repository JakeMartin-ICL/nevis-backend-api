from collections.abc import Generator

from sqlalchemy import create_engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app.config import get_settings


class Base(DeclarativeBase):
    pass


# Check pooled connections before use so a restarted database does not hand out stale connections.
engine = create_engine(get_settings().database_url, pool_pre_ping=True)

# Keep committed attributes available while FastAPI serializes returned ORM objects.
SessionLocal = sessionmaker(bind=engine, expire_on_commit=False)


def get_db() -> Generator[Session, None, None]:
    with SessionLocal() as session:
        yield session
