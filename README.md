# Nevis Backend API

Phase 1 of a FastAPI service for storing wealth management clients and their documents.

## Included

- SQLAlchemy 2.0 models for `Client` and `Document`
- PostgreSQL configuration and an Alembic migration
- `POST /clients`
- `POST /clients/{client_id}/documents`
- Pydantic request and response schemas
- API tests using an isolated SQLite database

Search and document summaries are intentionally deferred.

## Run locally

Requirements: Python 3.11+ and Docker.

```powershell
Copy-Item .env.example .env
docker compose up -d db
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
alembic upgrade head
uvicorn app.main:app --reload
```

Open `http://127.0.0.1:8000/docs` for the generated API documentation.

## Example requests

```powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/clients `
  -ContentType "application/json" `
  -Body '{"first_name":"John","last_name":"Doe","email":"john.doe@neviswealth.com","description":"Long-standing client","social_links":[]}'
```

Use the returned client ID to create a document:

```powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/clients/<client-id>/documents `
  -ContentType "application/json" `
  -Body '{"title":"Address proof","content":"Utility bill dated May 2026"}'
```

## Tests

```powershell
pytest
ruff check .
```
