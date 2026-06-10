import uuid
from datetime import datetime
from enum import StrEnum
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, EmailStr, Field, field_validator


class ClientCreate(BaseModel):
    first_name: str = Field(min_length=1, max_length=100)
    last_name: str = Field(min_length=1, max_length=100)
    email: EmailStr
    description: str | None = None
    social_links: list[str] = Field(default_factory=list)

    model_config = ConfigDict(str_strip_whitespace=True)

    @field_validator("email")
    @classmethod
    def normalize_email(cls, value: EmailStr) -> str:
        # Normalizing before persistence makes the unique constraint case-insensitive in practice.
        return str(value).lower()


class ClientResponse(BaseModel):
    id: uuid.UUID
    first_name: str
    last_name: str
    email: EmailStr
    description: str | None
    social_links: list[str]

    model_config = ConfigDict(from_attributes=True)


class DocumentCreate(BaseModel):
    title: str = Field(min_length=1, max_length=255)
    content: str = Field(min_length=1)

    model_config = ConfigDict(str_strip_whitespace=True)


class DocumentResponse(BaseModel):
    id: uuid.UUID
    client_id: uuid.UUID
    title: str
    content: str
    summary: str | None = Field(
        description=(
            "Cached summary, or null until one is generated through "
            "GET /documents/{id}/summary."
        )
    )
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)


class DocumentSummaryResponse(BaseModel):
    summary: str


class DataResetResource(StrEnum):
    DOCUMENTS = "documents"
    CLIENTS = "clients"
    ALL = "all"


class DataResetResponse(BaseModel):
    clients_deleted: int
    documents_deleted: int


class ClientSearchResult(ClientResponse):
    type: Literal["client"]
    score: float


class DocumentSearchResult(DocumentResponse):
    type: Literal["document"]
    score: float


SearchResult = Annotated[
    ClientSearchResult | DocumentSearchResult,
    Field(discriminator="type"),
]
