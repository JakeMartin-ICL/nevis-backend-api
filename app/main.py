from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException, status
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.api import router
from app.database import get_db
from app.embeddings import load_embedding_model


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    # Load once per application process rather than paying model startup cost per request.
    app.state.embedding_model = load_embedding_model()
    yield


app = FastAPI(title="Nevis Search API", version="1.0.0", lifespan=lifespan)
app.include_router(router)


@app.get(
    "/health",
    tags=["health"],
    summary="Check service readiness",
    description=(
        "Returns healthy only when the API can execute a query against PostgreSQL. "
        "This endpoint is public so container platforms can use it as a readiness probe."
    ),
    responses={503: {"description": "PostgreSQL is unavailable"}},
)
def health_check(db: Session = Depends(get_db)) -> dict[str, str]:
    try:
        db.execute(text("SELECT 1"))
    except SQLAlchemyError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database unavailable",
        ) from exc
    return {"status": "ok"}
