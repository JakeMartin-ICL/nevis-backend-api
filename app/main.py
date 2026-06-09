from fastapi import FastAPI

from app.api import router

app = FastAPI(title="Nevis Search API", version="1.0.0")
app.include_router(router)


@app.get("/health", tags=["health"])
def health_check() -> dict[str, str]:
    return {"status": "ok"}

